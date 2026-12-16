"""Few-shot adaptation of a leave-one-board-out mix model to the held-out board.

Expands pid/set embedding tables with new rows for the held-out board and fine-tunes on a fraction of its
labelled training climbs, then evaluates on its test split.
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from dataset import KilterDataset
from models import SetEncoder
from train import metrics, grade_ce
from mix_train import BoardDataset, evaluate

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def eval_mae(model, loader, device):
    model.eval(); ps, ys, vs = [], [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        p, _, _ = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
        ps.append(p.cpu().numpy()); ys.append(b['y'].cpu().numpy()); vs.append(b['v'].cpu().numpy())
    return metrics(np.concatenate(ps), np.concatenate(ys), np.concatenate(vs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--base-places', type=int, required=True)
    ap.add_argument('--base-sets', type=int, required=True)
    ap.add_argument('--fracs', default='0.01,0.03,0.05,0.10,0.25')
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--init', choices=['rand', 'zero'], default='rand')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='loo_grasshopper')
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ddir = Path(args.data_dir)
    n_gp = len(pd.read_csv(ddir / 'placements.csv'))
    NP, NS = args.base_places, args.base_sets
    model = SetEncoder(dim=128, layers=4, heads=4, dropout=0.1, ff_mult=4, use_ids=True, pool='cls_mean',
                       swiglu=True, emb_norm=True, attnres=True, use_mask_flag=True,
                       n_placements=NP + n_gp, n_sets=NS + 2).to(device)
    sd = torch.load(args.ckpt, map_location='cpu')
    if isinstance(sd, dict) and 'enc' in sd:
        sd = sd['enc']
    cur = model.state_dict()
    pid_std = float(sd['pid_emb.weight'].std()); set_std = float(sd['set_emb.weight'].std())
    def make_state():
        st = {}
        for k, v in cur.items():
            if k == 'pid_emb.weight':
                w = torch.zeros_like(v); w[:NP] = sd[k][:NP]
                if args.init == 'rand':
                    w[NP:] = torch.randn_like(w[NP:]) * pid_std
                st[k] = w
            elif k == 'set_emb.weight':
                w = torch.zeros_like(v); w[:NS] = sd[k][:NS]
                if args.init == 'rand':
                    w[NS:] = torch.randn_like(w[NS:]) * set_std
                st[k] = w
            else:
                st[k] = sd[k]
        return st
    model.load_state_dict(make_state())

    train_raw = KilterDataset('train', 5, 'sqrtlog', data_dir=str(ddir))
    val_raw = KilterDataset('val', 5, 'sqrtlog', data_dir=str(ddir))
    test_raw = KilterDataset('test', 5, 'sqrtlog', data_dir=str(ddir))
    train_b = BoardDataset(train_raw, NP, NS)
    val_dl = DataLoader(BoardDataset(val_raw, NP, NS), batch_size=512, collate_fn=KilterDataset.collate)
    test_dl = DataLoader(BoardDataset(test_raw, NP, NS), batch_size=512, collate_fn=KilterDataset.collate)
    climbs = np.unique(train_raw.df.climb_idx.to_numpy())
    rng = np.random.default_rng(args.seed)
    coll = KilterDataset.collate

    print(f'base NP={NP} +{n_gp} pids, NS={NS}+2 sets; train climbs={len(climbs)} val={len(val_raw)} test={len(test_raw)}', flush=True)
    for frac in [float(x) for x in args.fracs.split(',')]:
        n_cl = max(1, int(round(frac * len(climbs))))
        sel = set(rng.choice(climbs, size=n_cl, replace=False).tolist())
        idx = np.nonzero(train_raw.df.climb_idx.isin(sel).to_numpy())[0]
        sub = Subset(train_b, idx.tolist())
        lr_sched_steps = args.steps
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=lr_sched_steps, eta_min=args.lr * 0.05)
        dl = DataLoader(sub, batch_size=min(args.batch, max(8, len(idx))), shuffle=True, collate_fn=coll,
                        drop_last=False)
        best_val = 1e9; best_state = None; best_step = 0; step = 0
        # fresh base + fresh new rows per fraction to isolate the effect
        model.load_state_dict(make_state())
        t0 = time.time()
        while step < args.steps:
            model.train()
            for b in dl:
                if step >= args.steps:
                    break
                b = {k: v.to(device) for k, v in b.items()}
                pred, _, logits = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
                loss = (F.smooth_l1_loss(pred, b['y'], reduction='none', beta=1.0) * b['w']).mean()
                loss = loss + 0.3 * grade_ce(logits, b['y'], b['grade'], 0.0)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
                if step % 50 == 0 or step == args.steps:
                    vm = eval_mae(model, val_dl, device)['mae']
                    if vm < best_val:
                        best_val = vm; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        best_step = step
        if best_state is not None:
            model.load_state_dict(best_state)
        tm = eval_mae(model, test_dl, device)
        print(f'[{args.tag} frac={frac:.2f} init={args.init}] climbs={n_cl} rows={len(idx)} steps={step} '
              f'best_step={best_step} val {best_val:.4f} | TEST mae {tm["mae"]:.4f} exactV {tm["exact_v"]:.4f} '
              f'±1V {tm["within1_v"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
        row = dict(tag=args.tag, init=args.init, frac=frac, n_climbs=n_cl, n_rows=len(idx), steps=step,
                   best_step=best_step, val_mae=round(float(best_val), 4), test_mae=round(float(tm['mae']), 4),
                   exact_v=round(float(tm['exact_v']), 4), within1_v=round(float(tm['within1_v']), 4))
        pd.DataFrame([row]).to_csv(ROOT / 'results/fewshot_unseen_results.csv', mode='a',
                                   header=not (ROOT / 'results/fewshot_unseen_results.csv').exists(), index=False)

if __name__ == '__main__':
    main()
