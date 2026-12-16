"""Joint multi-board training: Kilter v2 + Tension (board conditioning via disjoint pid/set embeddings)."""
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from dataset import KilterDataset
from models import SetEncoder
from train import metrics, grade_ce

ROOT = Path(__file__).resolve().parents[1]


class BoardDataset(Dataset):
    """Wrap a KilterDataset, offsetting placement/set ids so boards get disjoint embeddings."""
    def __init__(self, base, pid_offset=0, set_offset=0):
        self.base = base; self.po = pid_offset; self.so = set_offset
    def __len__(self):
        return len(self.base)
    def __getitem__(self, i):
        tf, ids, cf, aidx, ascal, y, grade, w, v, ang, ci = self.base[i]
        ids = ids.clone(); ids[:, 0] += self.po; ids[:, 2] += self.so
        return (tf, ids, cf, aidx, ascal, y, grade, w, v, ang, ci)


@torch.no_grad()
def evaluate(model, loader, device, ce_w):
    model.eval(); ps, ys, vs = [], [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        p, _, _ = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
        ps.append(p.cpu().numpy()); ys.append(b['y'].cpu().numpy()); vs.append(b['v'].cpu().numpy())
    return metrics(np.concatenate(ps), np.concatenate(ys), np.concatenate(vs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dim', type=int, default=128); ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--heads', type=int, default=4); ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--epochs', type=int, default=15); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ce-weight', type=float, default=0.3)
    ap.add_argument('--kilter-dir', default=str(ROOT / 'data/processed_v2'))
    ap.add_argument('--tension-dir', default=str(ROOT / 'data/cross/tension/processed'))
    ap.add_argument('--pretrained', default='')
    ap.add_argument('--tag', default='mix')
    ap.add_argument('--save-model', default='')
    ap.add_argument('--save-preds', default='')
    ap.add_argument('--kilter-weight', type=float, default=1.0, help='multiply sample weights of Kilter rows')
    ap.add_argument('--tension-weight', type=float, default=1.0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True

    def mk(d, split):
        return KilterDataset(split, 5, 'sqrtlog', data_dir=d)
    ktr, kva, kte = mk(args.kilter_dir, 'train'), mk(args.kilter_dir, 'val'), mk(args.kilter_dir, 'test')
    ttr, tva, tte = mk(args.tension_dir, 'train'), mk(args.tension_dir, 'val'), mk(args.tension_dir, 'test')
    NP = 692 + 303; NS = 4
    ktr_b = BoardDataset(ktr, 0, 0); ttr_b = BoardDataset(ttr, 692, 2)
    kva_b = BoardDataset(kva, 0, 0); tva_b = BoardDataset(tva, 692, 2)
    kte_b = BoardDataset(kte, 0, 0); tte_b = BoardDataset(tte, 692, 2)
    if args.kilter_weight != 1.0 or args.tension_weight != 1.0:
        # wrap weights by monkeypatching w through Subset? simpler: scale inside a light wrapper
        class WDS(Dataset):
            def __init__(self, base, scale): self.base = base; self.s = scale
            def __len__(self): return len(self.base)
            def __getitem__(self, i):
                it = list(self.base[i]); it[7] = it[7] * self.s; return tuple(it)
        ktr_b = WDS(ktr_b, args.kilter_weight); ttr_b = WDS(ttr_b, args.tension_weight)
    tr = ConcatDataset([ktr_b, ttr_b])
    coll = KilterDataset.collate
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, collate_fn=coll)
    dl_kva = DataLoader(kva_b, batch_size=512, shuffle=False, collate_fn=coll)
    dl_tva = DataLoader(tva_b, batch_size=512, shuffle=False, collate_fn=coll)
    dl_kte = DataLoader(kte_b, batch_size=512, shuffle=False, collate_fn=coll)
    dl_tte = DataLoader(tte_b, batch_size=512, shuffle=False, collate_fn=coll)

    model = SetEncoder(dim=args.dim, layers=args.layers, heads=args.heads, dropout=0.1, ff_mult=4,
                       use_ids=True, pool='cls_mean', swiglu=True, emb_norm=True, attnres=True,
                       use_mask_flag=bool(args.pretrained), n_placements=NP, n_sets=NS).to(device)
    if args.pretrained:
        ck = torch.load(args.pretrained, map_location='cpu')
        sd = ck['enc'] if isinstance(ck, dict) and 'enc' in ck else ck
        cur = model.state_dict(); loaded = {}
        for k, v in sd.items():
            if k not in cur or (k.startswith('head.') or k.startswith('reg.') or k.startswith('cls_head.')):
                continue
            if cur[k].shape == v.shape:
                loaded[k] = v
            elif k == 'pid_emb.weight':
                w = cur[k].clone(); w[:v.shape[0]] = v; loaded[k] = w
            elif k == 'set_emb.weight':
                w = cur[k].clone(); w[:v.shape[0]] = v; loaded[k] = w
        model.load_state_dict(loaded, strict=False)
        print('pretrained matched', len(loaded), 'of', len(cur), flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = args.epochs * len(dl_tr); warm = int(0.05 * total_steps)
    def lr_at(step):
        if step < warm: return step / max(1, warm)
        t = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + np.cos(np.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    best = 1e9; best_state = None; best_info = None; t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        for b in dl_tr:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            pred, logb, logits = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
            loss = (F.smooth_l1_loss(pred, b['y'], reduction='none', beta=1.0) * b['w']).mean()
            loss = loss + args.ce_weight * grade_ce(logits, b['y'], b['grade'], 0.0)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        kv = evaluate(model, dl_kva, device, args.ce_weight); tv = evaluate(model, dl_tva, device, args.ce_weight)
        comb = (kv['mae'] * len(kva) + tv['mae'] * len(tva)) / (len(kva) + len(tva))
        if comb < best:
            best = comb; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_info = (ep, kv['mae'], tv['mae'], comb)
        print(f"[{args.tag} s{args.seed}] ep{ep:02d} kva {kv['mae']:.3f} tva {tv['mae']:.3f} comb {comb:.3f} "
              f"lr {sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)", flush=True)
    model.load_state_dict(best_state)
    kt = evaluate(model, dl_kte, device, args.ce_weight); tt = evaluate(model, dl_tte, device, args.ce_weight)
    sec = time.time() - t0
    print(f"[{args.tag} s{args.seed}] BEST ep{best_info[0]} | KILTER TEST mae {kt['mae']:.4f} exactV {kt['exact_v']:.4f} "
          f"±1V {kt['within1_v']:.4f} | TENSION TEST mae {tt['mae']:.4f} exactV {tt['exact_v']:.4f} ±1V {tt['within1_v']:.4f} | "
          f"params {n_params/1e6:.2f}M {sec:.0f}s", flush=True)
    if args.save_model:
        torch.save(best_state, args.save_model); print('saved', args.save_model, flush=True)
    row = dict(tag=args.tag, seed=args.seed, dim=args.dim, layers=args.layers, heads=args.heads, ff_mult=4,
               dropout=0.1, pid_dropout=0.0, use_ids=1, pool='cls_mean', batch=args.batch, lr=args.lr,
               wd=args.wd, epochs=args.epochs, ce_weight=args.ce_weight, min_asc=5, weighting='sqrtlog',
               qk_norm=0, swiglu=1, emb_norm=1, layerscale=0, attnres=1, shortconv=0, angle_film=0,
               pretrained=int(bool(args.pretrained)), freeze_encoder=0, coord_mode='abs', train_angle=-1,
               nll=0, test_scale_mean=None, exclude_ood=0, test_ood=0, params=n_params,
               val_mae=best_info[3], val_within1_v=0.0, test_mae=kt['mae'], test_within1_id=kt['within1_id'],
               test_exact_v=kt['exact_v'], test_within1_v=kt['within1_v'], sec=round(sec, 1),
               mix=str(args.tag), tension_test_mae=tt['mae'], tension_test_exact_v=tt['exact_v'],
               tension_test_within1_v=tt['within1_v'], val_kilter=best_info[1], val_tension=best_info[2])
    jdir = ROOT / 'results/json'; jdir.mkdir(exist_ok=True)
    (jdir / f"{args.tag}_s{args.seed}_{int(time.time())}.json").write_text(json.dumps(row, indent=1))
    import pandas as pd
    df = pd.DataFrame([row]); df.to_csv(ROOT / 'results/runs.csv', mode='a', header=False, index=False)
    print('saved results', flush=True)


if __name__ == '__main__':
    main()
