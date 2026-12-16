"""Few-shot adaptation of a vision-only LOO mix model to the held-out board (no new embeddings needed)."""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from dataset import KilterDataset
from models import SetEncoder
from train import metrics, grade_ce
from mix_train import BoardDataset

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def eval_ds(model, ds, device):
    model.eval(); ps, ys, vs = [], [], []
    dl = DataLoader(ds, batch_size=512, collate_fn=KilterDataset.collate)
    for b in dl:
        b = {k: v.to(device) for k, v in b.items()}
        p, _, _ = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
        ps.append(p.cpu().numpy()); ys.append(b['y'].cpu().numpy()); vs.append(b['v'].cpu().numpy())
    return metrics(np.concatenate(ps), np.concatenate(ys), np.concatenate(vs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--base-places', type=int, required=True)
    ap.add_argument('--vision-file', default='vision_dino_maskmean.npy')
    ap.add_argument('--fracs', default='0.01,0.03,0.05,0.10,0.25')
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='fewshot_vis')
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ddir = Path(args.data_dir)
    n_gp = len(pd.read_csv(ddir / 'placements.csv'))
    NP = args.base_places
    vf = np.load(ddir / args.vision_file).astype(np.float32)
    assert len(vf) == n_gp
    vf = (vf - vf.mean(0, keepdims=True)) / (vf.std(0, keepdims=True) + 1e-5)
    sd = torch.load(args.ckpt, map_location='cpu')
    if isinstance(sd, dict) and 'enc' in sd:
        sd = sd['enc']
    vis_table = torch.zeros(NP + n_gp, 384)
    if 'vis_table' in sd:
        vis_table[:NP] = sd['vis_table']
    vis_table[NP:] = torch.from_numpy(vf)
    vpd = int(sd['vis_proj.weight'].shape[0]) if 'vis_proj.weight' in sd else 32
    model = SetEncoder(dim=128, layers=4, heads=4, dropout=0.1, ff_mult=4, use_ids=False, pool='cls_mean',
                       swiglu=True, emb_norm=True, attnres=True, use_mask_flag=True,
                       n_placements=NP + n_gp, n_sets=2, vision_table=vis_table,
                       vis_proj_dim=vpd).to(dev)
    cur = model.state_dict(); new_sd = {}
    for k, v in cur.items():
        if k == 'vis_table':
            new_sd[k] = vis_table
        elif k in sd and sd[k].shape == v.shape:
            new_sd[k] = sd[k]
        else:
            raise RuntimeError(f'unmatched {k}: {None if k not in sd else tuple(sd[k].shape)} vs {tuple(v.shape)}')
    model.load_state_dict(new_sd)

    tr_raw = KilterDataset('train', 5, 'sqrtlog', data_dir=str(ddir))
    va_raw = KilterDataset('val', 5, 'sqrtlog', data_dir=str(ddir))
    te_raw = KilterDataset('test', 5, 'sqrtlog', data_dir=str(ddir))
    tr_b = BoardDataset(tr_raw, NP, 0)
    va_b = BoardDataset(va_raw, NP, 0)
    te_b = BoardDataset(te_raw, NP, 0)
    climbs = np.unique(tr_raw.df.climb_idx.to_numpy())
    rng = np.random.default_rng(args.seed)
    print(f'vis-only few-shot: NP={NP} +{n_gp}; train climbs={len(climbs)} val={len(va_raw)} test={len(te_raw)}', flush=True)
    z = eval_ds(model, te_b, dev)
    print(f'[zero-shot] TEST mae {z["mae"]:.4f} exactV {z["exact_v"]:.4f} ±1V {z["within1_v"]:.4f}', flush=True)
    for frac in [float(x) for x in args.fracs.split(',')]:
        n_cl = max(1, int(round(frac * len(climbs))))
        sel = set(rng.choice(climbs, size=n_cl, replace=False).tolist())
        idx = np.nonzero(tr_raw.df.climb_idx.isin(sel).to_numpy())[0]
        sub = Subset(tr_b, idx.tolist())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
        dl = DataLoader(sub, batch_size=min(args.batch, max(8, len(idx))), shuffle=True,
                        collate_fn=KilterDataset.collate)
        step = 0; best_val = 1e9; best_state = None; best_step = 0; t0 = time.time()
        # reset to base LOO weights per fraction
        base_state = {k: v.clone() for k, v in sd.items() if k in cur and cur[k].shape == sd[k].shape}
        base_state['vis_table'] = vis_table.clone()
        model.load_state_dict(base_state, strict=False)
        while step < args.steps:
            model.train()
            for b in dl:
                if step >= args.steps:
                    break
                b = {k: v.to(dev) for k, v in b.items()}
                pred, _, logits = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
                loss = (F.smooth_l1_loss(pred, b['y'], reduction='none', beta=1.0) * b['w']).mean()
                loss = loss + 0.3 * grade_ce(logits, b['y'], b['grade'], 0.0)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
                if step % 50 == 0 or step == args.steps:
                    vm = eval_ds(model, va_b, dev)['mae']
                    if vm < best_val:
                        best_val = vm; best_step = step
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict(best_state)
        tm = eval_ds(model, te_b, dev)
        print(f'[{args.tag} frac={frac:.2f}] climbs={n_cl} rows={len(idx)} best_step={best_step} '
              f'val {best_val:.4f} | TEST mae {tm["mae"]:.4f} exactV {tm["exact_v"]:.4f} '
              f'±1V {tm["within1_v"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
        row = dict(tag=args.tag, frac=frac, n_climbs=n_cl, n_rows=len(idx), best_step=best_step,
                   val_mae=round(float(best_val), 4), test_mae=round(float(tm['mae']), 4),
                   exact_v=round(float(tm['exact_v']), 4), within1_v=round(float(tm['within1_v']), 4))
        pd.DataFrame([row]).to_csv(ROOT / 'results/fewshot_vis_results.csv', mode='a',
                                   header=not (ROOT / 'results/fewshot_vis_results.csv').exists(), index=False)

if __name__ == '__main__':
    main()
