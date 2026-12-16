"""Climb -> full angle-difficulty curve model: one forward pass predicts difficulty at all 15 angles.

Dataset: one row per climb (usable label_valid, asc>=5 samples grouped by climb_idx), target is a
len-15 vector with NaNs for unobserved angles (+mask). Encoder is angle-agnostic (angle tokens fed as 0),
then a per-angle head produces the curve; loss is weighted SmoothL1 over observed entries only.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models import SetEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'processed'
N_ANGLES = 15  # 0..70 step 5
GRADE_TO_V = None


def build_grade_to_v():
    g = pd.read_csv(OUT / 'difficulty_grades.csv')
    g['v'] = g['v_grade'].str.extract(r'V(\d+)')[0].astype(int).fillna(0)
    mp = np.zeros(40, dtype=np.int64)
    for _, r in g.iterrows():
        if r['difficulty'] < 40:
            mp[int(r['difficulty'])] = int(r['v'])
    return mp


class CurveDataset(Dataset):
    def __init__(self, split='train', min_asc=5):
        tok = np.load(OUT / 'tokens.npz')
        self.off = tok['offsets']
        self.pid = tok['placement'].astype(np.int64)
        self.role = tok['role'].astype(np.int64)
        self.sid = tok['set_id'].astype(np.int64)
        self.tfeat = np.load(OUT / 'token_feats.npy')
        self.cfeat = np.load(OUT / 'climb_feats.npy')
        s = pd.read_parquet(OUT / 'samples.parquet')
        m = (s.split == split) & (s.label_valid == 1) & (s.ascensionist_count >= min_asc)
        s = s[m].copy()
        s['ai'] = (s.angle // 5).astype(int)
        # aggregate duplicates (climb, angle): mean difficulty, mean asc, mean quality
        g = s.groupby(['climb_idx', 'ai']).agg(dg=('difficulty_average', 'mean'),
                                                asc=('ascensionist_count', 'mean')).reset_index()
        self.climbs = np.sort(g.climb_idx.unique())
        ci2r = {int(c): i for i, c in enumerate(self.climbs)}
        n = len(self.climbs)
        self.tgt = np.full((n, N_ANGLES), 0.0, dtype=np.float32)
        self.mask = np.zeros((n, N_ANGLES), dtype=bool)
        self.w = np.zeros((n, N_ANGLES), dtype=np.float32)
        w = np.sqrt(np.log1p(g.asc.to_numpy(dtype=np.float32)))
        w = w / w.mean()
        for ci, ai, d, ww in zip(g.climb_idx.to_numpy(), g.ai.to_numpy(), g.dg.to_numpy(), w):
            r = ci2r[int(ci)]
            self.tgt[r, ai] = d
            self.mask[r, ai] = True
            self.w[r, ai] = ww
        # global normalize weights so mean over observed entries is 1
        self.w[self.mask] /= self.w[self.mask].mean()

    def __len__(self):
        return len(self.climbs)

    def __getitem__(self, i):
        ci = int(self.climbs[i])
        a, b = self.off[ci], self.off[ci + 1]
        tf = self.tfeat[a:b].copy(); tf[:, :5] /= 4.0
        ids = np.stack([self.pid[a:b], self.role[a:b], self.sid[a:b]], axis=1)
        cf = self.cfeat[ci].copy()
        cf[0] /= 30.0; cf[1] /= 20.0; cf[2] /= 20.0; cf[3:] /= 4.0
        return (torch.from_numpy(tf), torch.from_numpy(ids), torch.from_numpy(cf),
                torch.from_numpy(self.tgt[i]), torch.from_numpy(self.mask[i]),
                torch.from_numpy(self.w[i]), torch.tensor(ci))

    @staticmethod
    def collate(batch):
        tfs, ids, cfs, tgts, mks, ws, cis = zip(*batch)
        lens = torch.tensor([len(t) for t in tfs]); L = int(lens.max()); B = len(batch)
        tf = torch.zeros(B, L, 6); idt = torch.zeros(B, L, 3, dtype=torch.long)
        for k, (a, b) in enumerate(zip(tfs, ids)):
            tf[k, :len(a)] = a; idt[k, :len(b)] = b
        mask = torch.arange(L)[None, :] >= lens[:, None]
        return dict(tf=tf, ids=idt, cfeat=torch.stack(cfs), tgt=torch.stack(tgts),
                    obs=torch.stack(mks), w=torch.stack(ws), climb_idx=torch.stack(cis), mask=mask)


class CurveModel(nn.Module):
    def __init__(self, dim=128, layers=4, heads=4, dropout=0.1, swiglu=True, attnres=True,
                 emb_norm=True, pretrained=''):
        super().__init__()
        self.enc = SetEncoder(dim=dim, layers=layers, heads=heads, dropout=dropout,
                              swiglu=swiglu, attnres=attnres, emb_norm=emb_norm,
                              use_mask_flag=bool(pretrained))
        if pretrained:
            ck = torch.load(pretrained, map_location='cpu')
            sd = ck['enc'] if isinstance(ck, dict) and 'enc' in ck else ck
            cur = self.enc.state_dict()
            sd = {k: v for k, v in sd.items() if k in cur and cur[k].shape == v.shape
                  and not (k.startswith('head.') or k.startswith('reg.') or k.startswith('cls_head.'))}
            miss, _ = self.enc.load_state_dict(sd, strict=False)
            print(f'pretrained loaded: matched={len(sd)} missing={len(miss)}', flush=True)
        self.a_emb = nn.Embedding(N_ANGLES, 32)
        self.a_mlp = nn.Sequential(nn.Linear(2 * dim + 33, dim), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))
        ang = torch.arange(N_ANGLES, dtype=torch.float32) * 5.0 / 90.0
        self.register_buffer('ang_scalar', ang.unsqueeze(-1))
        self.register_buffer('ang_ids', torch.arange(N_ANGLES, dtype=torch.long))

    def forward(self, tf, ids, cfeat, mask):
        B = tf.shape[0]
        zero_idx = torch.zeros(B, dtype=torch.long, device=tf.device)
        zero_s = torch.zeros(B, device=tf.device)
        h, pad = self.enc.encode(tf, ids, cfeat, zero_idx, zero_s, mask)
        valid = (~pad[:, 2:]).unsqueeze(-1).to(h.dtype)
        mean = (h[:, 2:] * valid).sum(1) / valid.sum(1).clamp(min=1)
        p = torch.cat([h[:, 0], mean], dim=-1)                      # [B, 2*dim]
        a_tok = torch.cat([self.a_emb(self.ang_ids), self.ang_scalar], dim=-1)  # [15,33]
        q = torch.cat([p.unsqueeze(1).expand(B, N_ANGLES, -1),
                       a_tok.unsqueeze(0).expand(B, -1, -1)], dim=-1)
        return self.a_mlp(q).squeeze(-1)                            # [B,15]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, tgts, obss = [], [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        p = model(b['tf'], b['ids'], b['cfeat'], b['mask'])
        preds.append(p.cpu().numpy()); tgts.append(b['tgt'].cpu().numpy()); obss.append(b['obs'].cpu().numpy())
    P = np.concatenate(preds); T = np.concatenate(tgts); O = np.concatenate(obss)
    err = np.abs(P - T)
    overall = float(err[O].mean())
    per_angle = {int(a * 5): [int(O[:, a].sum()), round(float(err[O[:, a], a].mean()), 3)]
                 for a in range(N_ANGLES) if O[:, a].sum() > 0}
    multi = O.sum(1) >= 2
    multi_mae = float(err[multi][O[multi]].mean()) if multi.any() else float('nan')
    # delta consistency on climbs observed at >=2 angles
    dp, dt = [], []
    for a in range(N_ANGLES):
        for b2 in range(a + 1, N_ANGLES):
            sel = multi & O[:, a] & O[:, b2]
            if sel.any():
                dp.append(P[sel, b2] - P[sel, a]); dt.append(T[sel, b2] - T[sel, a])
    dp = np.concatenate(dp) if dp else np.array([0.]); dt = np.concatenate(dt) if dt else np.array([0.])
    r = float(np.corrcoef(dp, dt)[0, 1]) if len(dp) > 1 else float('nan')
    return dict(mae=overall, per_angle=per_angle, multi_climb_mae=multi_mae,
                n_multi=int(multi.sum()), delta_corr=r,
                delta_mae=float(np.abs(dp - dt).mean()) if len(dp) else float('nan'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dim', type=int, default=128)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-swiglu', action='store_true')
    ap.add_argument('--no-attnres', action='store_true')
    ap.add_argument('--no-embnorm', action='store_true')
    ap.add_argument('--min-asc', type=int, default=5)
    ap.add_argument('--pretrained', type=str, default='')
    ap.add_argument('--tag', type=str, default='curve')
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True

    tr = CurveDataset('train', args.min_asc); va = CurveDataset('val', args.min_asc); te = CurveDataset('test', args.min_asc)
    print(f'curve dataset: train {len(tr)} climbs, val {len(va)}, test {len(te)}', flush=True)
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, collate_fn=CurveDataset.collate)
    dl_va = DataLoader(va, batch_size=512, shuffle=False, collate_fn=CurveDataset.collate)
    dl_te = DataLoader(te, batch_size=512, shuffle=False, collate_fn=CurveDataset.collate)

    model = CurveModel(dim=args.dim, layers=args.layers, heads=args.heads, dropout=args.dropout,
                       swiglu=not args.no_swiglu, attnres=not args.no_attnres,
                       emb_norm=not args.no_embnorm, pretrained=args.pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total = args.epochs * len(dl_tr); warm = int(0.05 * total)
    def lr_at(step):
        if step < warm: return step / max(1, warm)
        t = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + np.cos(np.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    best = 1e9; best_state = None; t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        for b in dl_tr:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            p = model(b['tf'], b['ids'], b['cfeat'], b['mask'])
            l = F.smooth_l1_loss(p, b['tgt'], reduction='none', beta=1.0) * b['w'] * b['obs']
            loss = l.sum() / (b['w'] * b['obs']).sum().clamp(min=1e-6)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        vm = evaluate(model, dl_va, device)
        if vm['mae'] < best:
            best = vm['mae']; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[{args.tag} s{args.seed}] ep{ep:02d} val mae {vm['mae']:.3f} multi {vm['multi_climb_mae']:.3f} "
              f"dcorr {vm['delta_corr']:.3f} ({time.time()-t0:.0f}s)", flush=True)

    model.load_state_dict(best_state)
    tm = evaluate(model, dl_te, device)
    sec = time.time() - t0
    print(f"[{args.tag} s{args.seed}] BEST val {best:.4f} | TEST mae {tm['mae']:.4f} "
          f"multi_climb_mae {tm['multi_climb_mae']:.4f} (n={tm['n_multi']}) delta_corr {tm['delta_corr']:.3f} "
          f"delta_mae {tm['delta_mae']:.3f} | per-angle {tm['per_angle']} | params {n_params/1e6:.2f}M {sec:.0f}s", flush=True)
    jdir = ROOT / 'results' / 'json'; jdir.mkdir(parents=True, exist_ok=True)
    row = dict(tag=args.tag, seed=args.seed, dim=args.dim, layers=args.layers, epochs=args.epochs,
               pretrained=int(bool(args.pretrained)), params=n_params, val_mae=best, test_mae=tm['mae'],
               multi_climb_mae=tm['multi_climb_mae'], delta_corr=tm['delta_corr'], delta_mae=tm['delta_mae'],
               per_angle=json.dumps(tm['per_angle']), sec=round(sec, 1))
    (jdir / f"curve_{args.tag}_s{args.seed}_{int(time.time())}.json").write_text(json.dumps(row, indent=1))


if __name__ == '__main__':
    main()
