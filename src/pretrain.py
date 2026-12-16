"""Masked-hold pretraining (H9): mask 15% of holds, predict placement / role / set / xy.

Trained on all labelled-format climbs except the test split (train+val climbs, no grade labels used).
Saves encoder weights to ckpt/mlm_pretrain.pt for fine-tuning via `train.py --pretrained`.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models import SetEncoder
from dataset import ANGLE2IDX

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__import__('os').environ.get('KILTER_OUT', ROOT / 'data' / 'processed'))
ANGLES = np.arange(0, 75, 5)


class MLMClimbs(Dataset):
    def __init__(self, grade_cond=False):
        tok = np.load(OUT / 'tokens.npz')
        self.off = tok['offsets']; self.pid = tok['placement'].astype(np.int64)
        self.role = tok['role'].astype(np.int64); self.sid = tok['set_id'].astype(np.int64)
        self.tfeat = np.load(OUT / 'token_feats.npy'); self.cfeat = np.load(OUT / 'climb_feats.npy')
        climbs = pd.read_parquet(OUT / 'climbs.parquet')
        keep = np.where(climbs.split.to_numpy() != 'test')[0]
        self.climbs = keep
        self.grade_cond = grade_cond
        s = pd.read_parquet(OUT / 'samples.parquet', columns=['climb_idx', 'angle'])
        self.angle_map = s.groupby('climb_idx')['angle'].apply(list).to_dict()
        self.grade_map = {}
        if grade_cond:
            s2 = pd.read_parquet(OUT / 'samples.parquet', columns=['climb_idx', 'angle', 'grade_id', 'ascensionist_count', 'label_valid', 'split'])
            s2 = s2[(s2.split != 'test') & (s2.label_valid == 1) & (s2.ascensionist_count >= 5)]
            for ci, g in s2.groupby('climb_idx'):
                self.grade_map[int(ci)] = [(int(a), int(gb)) for a, gb in
                                            zip(g.angle.to_numpy(), np.clip(g.grade_id.to_numpy(), 10, 33) - 10)]
        self.mask_prob = 0.15

    def __len__(self):
        return len(self.climbs)

    def __getitem__(self, i):
        ci = int(self.climbs[i])
        a, b = self.off[ci], self.off[ci + 1]
        m = b - a
        tf = self.tfeat[a:b].copy(); tf[:, :5] /= 4.0
        ids = np.stack([self.pid[a:b], self.role[a:b], self.sid[a:b]], axis=1)
        cf = self.cfeat[ci].copy(); cf[0] /= 30; cf[1] /= 20; cf[2] /= 20; cf[3:] /= 4
        angs = self.angle_map.get(ci)
        gl = self.grade_map.get(ci) if self.grade_cond else None
        if gl:
            ang, gb = gl[int(np.random.randint(len(gl)))]
        else:
            ang = int(np.random.choice(angs)) if angs else int(np.random.choice(ANGLES))
            gb = 24
        rng = np.random.default_rng()
        mk = rng.random(m) < self.mask_prob
        if not mk.any():
            mk[rng.integers(m)] = True
        return (torch.from_numpy(tf.astype(np.float32)), torch.from_numpy(ids),
                torch.from_numpy(cf.astype(np.float32)),
                torch.tensor(ANGLE2IDX.get(ang, 0), dtype=torch.long),
                torch.tensor(ang / 90.0, dtype=torch.float32),
                torch.from_numpy(mk), torch.tensor(gb, dtype=torch.long))

    @staticmethod
    def collate(batch):
        tfs, idss, cfs, aidx, ascal, mks, gbs = zip(*batch)
        lens = torch.tensor([len(t) for t in tfs]); L = int(lens.max()); B = len(batch)
        tf = torch.zeros(B, L, 6); idt = torch.zeros(B, L, 3, dtype=torch.long)
        mk = torch.zeros(B, L, dtype=torch.bool)
        for k, (a, b, c) in enumerate(zip(tfs, idss, mks)):
            tf[k, :len(a)] = a; idt[k, :len(b)] = b; mk[k, :len(c)] = c
        mask = torch.arange(L)[None, :] >= lens[:, None]
        return dict(tf=tf, ids=idt, cfeat=torch.stack(cfs), aidx=torch.stack(aidx),
                    ascal=torch.stack(ascal), mask=mask, masked=mk, grade=torch.stack(gbs))


class MLM(nn.Module):
    def __init__(self, dim=128, layers=4, heads=4, dropout=0.1, swiglu=True, attnres=True,
                 emb_norm=True, grade_cond=False):
        super().__init__()
        self.enc = SetEncoder(dim=dim, layers=layers, heads=heads, dropout=dropout,
                              use_ids=True, swiglu=swiglu, attnres=attnres, emb_norm=emb_norm,
                              use_mask_flag=True, use_grade_cond=grade_cond)
        self.place_head = nn.Linear(dim, 692)
        self.role_head = nn.Linear(dim, 4)
        self.set_head = nn.Linear(dim, 2)
        self.xy_head = nn.Linear(dim, 2)

    def forward(self, b):
        h, pad = self.enc.encode(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'],
                                 b['mask'], masked=b['masked'], grade_idx=b.get('grade'))
        tok = h[:, 2:]                       # drop cls + glob tokens
        sel = torch.nonzero(b['masked'], as_tuple=False)
        rows, cols = sel[:, 0], sel[:, 1]
        f = tok[rows, cols]
        return dict(
            place=self.place_head(f),
            role=self.role_head(f),
            set=self.set_head(f),
            xy=self.xy_head(f),
            t_place=b['ids'][rows, cols, 0],
            t_role=b['ids'][rows, cols, 1],
            t_set=b['ids'][rows, cols, 2],
            t_xy=b['tf'][rows, cols, :2],
            n=len(sel),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dim', type=int, default=128)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-swiglu', action='store_true')
    ap.add_argument('--soft', action='store_true', help='distance-kernel soft target over placements')
    ap.add_argument('--grade-cond', action='store_true', help='condition masked-hold prediction on grade bin (24=unknown)')
    ap.add_argument('--sigma', type=float, default=0.06, help='kernel sigma in metres')
    ap.add_argument('--dist-weight', type=float, default=0.5, help='expected-distance loss weight')
    ap.add_argument('--out', type=str, default='ckpt/mlm_pretrain.pt')
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True

    ds = MLMClimbs(grade_cond=args.grade_cond)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, collate_fn=MLMClimbs.collate)
    model = MLM(dim=args.dim, layers=args.layers, heads=args.heads,
                swiglu=not args.no_swiglu, grade_cond=args.grade_cond).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * len(dl); warm = int(0.05 * total)
    def lr_at(step):
        if step < warm: return step / max(1, warm)
        t = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + np.cos(np.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    t0 = time.time()
    print(f'MLM: {len(ds)} climbs, {len(dl)} steps/epoch, device {device}, soft={args.soft}', flush=True)
    if args.soft:
        pl = pd.read_csv(OUT / 'placements.csv')
        Pxy = torch.tensor(np.stack([pl['x'].to_numpy(), pl['y'].to_numpy()], 1) * 0.0254 / 4.0,
                           dtype=torch.float32, device=device)  # same scaled units as tf[:, :2]
        sig = args.sigma / 4.0
        print('soft target: sigma(m)=', args.sigma, 'coords', tuple(Pxy.shape), flush=True)

    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0; n = 0; ap_ = 0; ar_ = 0
        for b in dl:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            o = model(b)
            if args.soft:
                d = torch.cdist(o['t_xy'], Pxy)                     # [n, 692] scaled units
                q = torch.softmax(-(d ** 2) / (2 * sig ** 2), -1)
                logp = F.log_softmax(o['place'], -1)
                place_loss = -(q * logp).sum(-1).mean()
                pd_ = torch.softmax(o['place'], -1)
                dist_loss = (pd_ * d).sum(-1).mean() * 4.0          # back to metres
            else:
                place_loss = F.cross_entropy(o['place'], o['t_place'])
                dist_loss = torch.tensor(0.0, device=device)
            loss = (place_loss
                    + args.dist_weight * dist_loss
                    + 0.3 * F.cross_entropy(o['role'], o['t_role'])
                    + 0.2 * F.cross_entropy(o['set'], o['t_set'])
                    + 1.0 * F.smooth_l1_loss(o['xy'], o['t_xy'], beta=1.0))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss) * o['n']; n += o['n']
            ap_ += float((o['place'].argmax(-1) == o['t_place']).sum())
            ar_ += float((o['role'].argmax(-1) == o['t_role']).sum())
        print(f'ep{ep:02d} loss {tot/n:.3f} place_acc {ap_/n:.3f} role_acc {ar_/n:.3f} '
              f'({time.time()-t0:.0f}s)', flush=True)

    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'enc': model.enc.state_dict(), 'args': vars(args), 'cfg': model.enc.cfg}, outp)
    print('saved', outp)


if __name__ == '__main__':
    main()
