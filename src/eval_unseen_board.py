"""Zero-shot evaluation of a mix model on a held-out board (placements/sets unseen during training).

Adds one unknown pid row and one unknown set row (zero or mean of trained embeddings) and maps all of the
held-out board's placement ids / set ids to those unknown rows.
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from dataset import KilterDataset
from models import SetEncoder
from train import metrics

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--n-places', type=int, required=True)
    ap.add_argument('--n-sets', type=int, required=True)
    ap.add_argument('--unknown', choices=['zero', 'mean'], default='zero')
    ap.add_argument('--tag', default='unseen')
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NP, NS = args.n_places, args.n_sets
    model = SetEncoder(dim=128, layers=4, heads=4, swiglu=True, attnres=True, emb_norm=True,
                       use_mask_flag=True, n_placements=NP + 1, n_sets=NS + 1).to(device)
    sd = torch.load(args.ckpt, map_location='cpu')
    if isinstance(sd, dict) and 'enc' in sd:
        sd = sd['enc']
    cur = model.state_dict()
    new_sd = {}
    for k, v in cur.items():
        if k == 'pid_emb.weight':
            w = torch.zeros_like(v)
            w[:NP] = sd[k][:NP]
            if args.unknown == 'mean':
                w[NP] = sd[k][:NP].mean(0)
            new_sd[k] = w
        elif k == 'set_emb.weight':
            w = torch.zeros_like(v)
            w[:NS] = sd[k][:NS]
            if args.unknown == 'mean':
                w[NS] = sd[k][:NS].mean(0)
            new_sd[k] = w
        elif k in sd and sd[k].shape == v.shape:
            new_sd[k] = sd[k]
        else:
            raise RuntimeError(f'missing/mismatched key {k}: {None if k not in sd else sd[k].shape} vs {v.shape}')
    model.load_state_dict(new_sd)
    model.eval()

    tdir = Path(args.data_dir)
    ds = KilterDataset('test', 5, 'sqrtlog', data_dir=str(tdir))
    dl = DataLoader(ds, batch_size=512, collate_fn=KilterDataset.collate)
    P, Y, V = [], [], []
    for b in dl:
        b = {k: v.to(device) for k, v in b.items()}
        ids = b['ids'].clone()
        ids[..., 0] = NP      # unknown placement
        ids[..., 2] = NS      # unknown board/set
        p, _, _ = model(b['tf'], ids, b['cfeat'], b['aidx'], b['ascal'], b['mask'])
        P.append(p.cpu().numpy()); Y.append(b['y'].cpu().numpy()); V.append(b['v'].cpu().numpy())
    p, y, v = np.concatenate(P), np.concatenate(Y), np.concatenate(V)
    m = metrics(p, y, v)
    st = pd.read_parquet(tdir / 'samples.parquet')
    tr = st[(st.split == 'train') & (st.label_valid == 1) & (st.ascensionist_count >= 5)]
    mean_base = float(np.abs(y - tr.difficulty_average.mean()).mean())
    print(f'[{args.tag} {args.unknown}] ZERO-SHOT unseen board test mae {m["mae"]:.4f} (n={len(y)}) | mean-pred baseline {mean_base:.4f}', flush=True)
    jdir = ROOT / 'results/json'; jdir.mkdir(exist_ok=True)
    row = dict(tag=args.tag, unknown=args.unknown, ckpt=args.ckpt, data_dir=str(tdir),
               test_mae=round(float(m['mae']), 4), mean_baseline=round(mean_base, 4), n=int(len(y)))
    (jdir / f'{args.tag}_{args.unknown}_{int(time.time())}.json').write_text(json.dumps(row, indent=1))
    pd.DataFrame([row]).to_csv(ROOT / 'results/unseen_board_results.csv', mode='a',
                               header=not (ROOT / 'results/unseen_board_results.csv').exists(), index=False)

if __name__ == '__main__':
    main()
