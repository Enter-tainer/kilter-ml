"""Vision-embedding experiment on Tension Board 1 (layout 9): unseen-hold generalization.

Uses per-placement DINOv2-small features of hold patches (hold_patches96_clean.npz -> vision_dino.npy).
Modes: pid (baseline placement embeddings), pid+vis, vis (vision only), full_pid / full_pid+vis (no holdout).
Unseen-hold OOD split: 12 random placements (seed 0) never appear in train/val; test split into
seen-climb subset and OOD subset (climbs containing >=1 unseen placement). Unseen pid rows are zeroed
in pid_emb for both baseline & vision models (so unknown hold id = zero vector).
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from dataset import KilterDataset
from models import SetEncoder
from train import metrics, grade_ce

ROOT = Path(__file__).resolve().parents[1]
TDIR = ROOT / 'data/cross/tension/processed'


def evaluate(model, loader, device, ce_w=0.3):
    model.eval(); ps, ys, vs = [], [], []
    with torch.no_grad():
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            p, _, _ = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
            ps.append(p.cpu().numpy()); ys.append(b['y'].cpu().numpy()); vs.append(b['v'].cpu().numpy())
    if not ps:
        return dict(mae=float('nan'), exact_v=0, within1_v=0, n=0)
    m = metrics(np.concatenate(ps), np.concatenate(ys), np.concatenate(vs)); m['n'] = int(sum(len(x) for x in ps))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='pid', choices=['pid', 'pid+vis', 'vis', 'full_pid', 'full_pid+vis', 'full_vis'])
    ap.add_argument('--data-dir', default=str(TDIR))
    ap.add_argument('--feats', default='')
    ap.add_argument('--unseen', type=int, default=-1, help='#held-out placements (-1 = max(4, round(0.04*N)))')
    ap.add_argument('--unseen-seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=15); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--min-steps', type=int, default=300, help='raise epochs so small datasets get at least this many optimizer steps (0=off)')
    ap.add_argument('--sample-pid-dropout', type=float, default=0.0, help='prob of zeroing pid embeddings for the whole climb during training (forces vision use)')
    ap.add_argument('--dim', type=int, default=128); ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--batch', type=int, default=512); ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--tag', default='')
    ap.add_argument('--save-model', default='')
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True

    tdir = Path(args.data_dir)
    if not args.feats:
        args.feats = str(tdir / 'vision_dino.npy')
    n_places = len(pd.read_csv(tdir / 'placements.csv'))
    if args.unseen < 0:
        args.unseen = max(4, int(round(0.04 * n_places)))
    full = args.mode.startswith('full_')
    use_ids = args.mode in ('pid', 'pid+vis', 'full_pid', 'full_pid+vis')
    use_vis = 'vis' in args.mode
    feats = np.load(args.feats).astype(np.float32)
    feats = (feats - feats.mean(0, keepdims=True)) / (feats.std(0, keepdims=True) + 1e-5)
    vt = torch.from_numpy(feats)

    ds = {s: KilterDataset(s, 5, 'sqrtlog', data_dir=str(tdir)) for s in ('train', 'val', 'test')}
    rng = np.random.default_rng(args.unseen_seed)
    unseen = rng.choice(n_places, args.unseen, replace=False)
    tok_off, tok_pid = ds['train'].off, ds['train'].pid
    mark = np.isin(tok_pid, unseen).astype(np.int32)
    has = np.add.reduceat(mark, tok_off[:-1]) > 0  # per climb

    def sel(d, want_ood):
        ci = d.climb_idx
        h = has[ci]
        keep = h if want_ood else ~h
        return Subset(d, np.nonzero(keep)[0].tolist())

    coll = KilterDataset.collate
    if full:
        tr, va = ds['train'], ds['val']
        te_seen = te_ood = None
        dl_te = DataLoader(ds['test'], batch_size=512, collate_fn=coll)
    else:
        tr = sel(ds['train'], False); va = sel(ds['val'], False)
        te_seen = sel(ds['test'], False); te_ood = sel(ds['test'], True)
        dl_te = {k: DataLoader(v, batch_size=512, collate_fn=coll) for k, v in
                 [('seen', te_seen), ('ood', te_ood)]}
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, collate_fn=coll)
    dl_va = DataLoader(va, batch_size=512, collate_fn=coll)

    model = SetEncoder(dim=args.dim, layers=args.layers, heads=4, dropout=0.1, ff_mult=4,
                       use_ids=use_ids, pool='cls_mean', swiglu=True, emb_norm=True, attnres=True,
                       vision_table=vt if use_vis else None,
                       sample_pid_dropout=args.sample_pid_dropout).to(device)
    # zero unseen pid rows so "unknown hold id" -> zero vector
    if not full and use_ids:
        with torch.no_grad():
            model.pid_emb.weight[torch.from_numpy(unseen.astype(np.int64)).to(device)] = 0.0
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    spe_ = max(1, len(dl_tr))
    epochs = args.epochs
    if args.min_steps > 0:
        epochs = max(epochs, (args.min_steps + spe_ - 1) // spe_)
    total_steps = epochs * spe_; warm = int(0.05 * total_steps)
    def lr_at(step):
        if step < warm: return step / max(1, warm)
        t = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + np.cos(np.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    best = 1e9; best_state = None; t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for b in dl_tr:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            pred, logb, logits = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
            loss = (F.smooth_l1_loss(pred, b['y'], reduction='none', beta=1.0) * b['w']).mean()
            loss = loss + 0.3 * grade_ce(logits, b['y'], b['grade'], 0.0)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        vm = evaluate(model, dl_va, device)
        if vm['mae'] < best:
            best = vm['mae']; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    sec = time.time() - t0
    tag = args.tag or args.mode
    if full:
        tm = evaluate(model, dl_te, device)
        line = f"[{tag} s{args.seed}] val {best:.4f} TEST mae {tm['mae']:.4f} exactV {tm['exact_v']:.4f} ±1V {tm['within1_v']:.4f} params {n_params/1e6:.2f}M {sec:.0f}s"
        row = dict(tag=tag, data_dir=str(tdir), mode=args.mode, unseen=0, seed=args.seed, val_mae=best, test_mae=tm['mae'],
                   test_exact_v=tm['exact_v'], test_within1_v=tm['within1_v'], n_test=tm['n'], sec=round(sec, 1))
    else:
        ts = evaluate(model, dl_te['seen'], device); to = evaluate(model, dl_te['ood'], device)
        line = (f"[{tag} s{args.seed}] val {best:.4f} | SEEN mae {ts['mae']:.4f} (n={ts['n']}) | OOD mae {to['mae']:.4f} "
                f"(n={to['n']}, exactV {to['exact_v']:.4f}, ±1V {to['within1_v']:.4f}) | params {n_params/1e6:.2f}M {sec:.0f}s")
        row = dict(tag=tag, data_dir=str(tdir), mode=args.mode, pid_dropout=args.sample_pid_dropout, unseen=args.unseen, unseen_seed=args.unseen_seed, seed=args.seed,
                   val_mae=best, test_seen_mae=ts['mae'], test_seen_n=ts['n'], test_ood_mae=to['mae'],
                   test_ood_exact_v=to['exact_v'], test_ood_within1_v=to['within1_v'], test_ood_n=to['n'],
                   sec=round(sec, 1))
    print(line, flush=True)
    if args.save_model:
        torch.save(best_state, args.save_model); print('saved', args.save_model, flush=True)
    jdir = ROOT / 'results/json'; jdir.mkdir(exist_ok=True)
    (jdir / f"{tag}_s{args.seed}_{int(time.time())}.json").write_text(json.dumps(row, indent=1))
    pd.DataFrame([row]).to_csv(ROOT / 'results/vision_results.csv', mode='a',
                               header=not (ROOT / 'results/vision_results.csv').exists(), index=False)


if __name__ == '__main__':
    main()
