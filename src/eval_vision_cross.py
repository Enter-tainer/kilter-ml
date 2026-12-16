"""Zero-shot cross-board evaluation of a vision-only model on another board's processed dataset."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from dataset import KilterDataset
from models import SetEncoder
from train import metrics

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--feats', default='')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    tdir = Path(args.data_dir)
    feats_path = Path(args.feats) if args.feats else tdir / 'vision_dino.npy'
    vf = np.load(feats_path).astype(np.float32)
    vf = (vf - vf.mean(0, keepdims=True)) / (vf.std(0, keepdims=True) + 1e-5)
    vt = torch.from_numpy(vf)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SetEncoder(dim=128, layers=4, heads=4, swiglu=True, attnres=True, emb_norm=True,
                       use_ids=False, vision_table=vt).to(device)
    ck = torch.load(args.ckpt, map_location='cpu')
    sd = ck['enc'] if isinstance(ck, dict) and 'enc' in ck else ck
    cur = model.state_dict()
    sd = {k: v for k, v in sd.items() if k in cur and cur[k].shape == v.shape}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f'loaded {len(sd)} params; skipped {len(cur)-len(sd)} (shape-mismatch)', flush=True)
    model.eval()
    ds = KilterDataset('test', 5, 'sqrtlog', data_dir=str(tdir))
    dl = DataLoader(ds, batch_size=512, collate_fn=KilterDataset.collate)
    P, Y, V = [], [], []
    with torch.no_grad():
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}
            p, _, _ = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
            P.append(p.cpu().numpy()); Y.append(b['y'].cpu().numpy()); V.append(b['v'].cpu().numpy())
    p, y, v = np.concatenate(P), np.concatenate(Y), np.concatenate(V)
    m = metrics(p, y, v)
    # mean-prediction baseline using this dataset's train mean
    import sqlite3
    st = pd.read_parquet(tdir / 'samples.parquet')
    tr = st[(st.split == 'train') & (st.label_valid == 1) & (st.ascensionist_count >= 5)]
    mean_base = float(np.abs(y - tr.difficulty_average.mean()).mean())
    print(f'[{args.tag or tdir.name}] ZERO-SHOT TEST mae {m["mae"]:.4f} (n={len(y)}) | mean-pred baseline {mean_base:.4f}', flush=True)
    print('  per-angle:', {int(k): vv for k, vv in m.get('per_angle', {}).items()}, flush=True)
    jdir = ROOT / 'results/json'; jdir.mkdir(exist_ok=True)
    row = dict(tag=args.tag or f'zeroshot_{tdir.name}', ckpt=args.ckpt, data_dir=str(tdir),
               test_mae=round(float(m['mae']), 4), mean_baseline=round(mean_base, 4), n=int(len(y)))
    (jdir / f'{row["tag"]}_{int(__import__("time").time())}.json').write_text(json.dumps(row, indent=1))
    pd.DataFrame([row]).to_csv(ROOT / 'results/vision_cross_results.csv', mode='a',
                               header=not (ROOT / 'results/vision_cross_results.csv').exists(), index=False)

if __name__ == '__main__':
    main()
