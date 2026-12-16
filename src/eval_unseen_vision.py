"""Zero-shot eval on a held-out board with vision features: base LOO vision model, unknown pid/set rows,
vision_table extended with the held-out board's normalized DINOv2 features."""
import argparse, json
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
    ap.add_argument('--no-vision', action='store_true')
    ap.add_argument('--no-ids', action='store_true', help='model trained --vision-only (no pid embeddings, shared set emb, n_sets=2)')
    ap.add_argument('--vision-file', default='vision_dino.npy')
    ap.add_argument('--geom-radius', action='store_true')
    ap.add_argument('--tag', default='unseen_vis')
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NP, NS = args.n_places, args.n_sets
    sd = torch.load(args.ckpt, map_location='cpu')
    if isinstance(sd, dict) and 'enc' in sd:
        sd = sd['enc']
    tdir = Path(args.data_dir)
    pl = pd.read_csv(tdir / 'placements.csv')
    n_gp = len(pl)
    vf = np.load(tdir / args.vision_file).astype(np.float32)
    assert len(vf) == n_gp, (len(vf), n_gp)
    vf = (vf - vf.mean(0, keepdims=True)) / (vf.std(0, keepdims=True) + 1e-5)
    vdim = int(sd['vis_table'].shape[1]) if 'vis_table' in sd else int(vf.shape[1])
    base_v = sd['vis_table'] if 'vis_table' in sd else torch.zeros(NP, vdim)
    vis_table = torch.zeros(NP + n_gp, vdim)
    vis_table[:NP] = base_v
    vis_table[NP:] = torch.from_numpy(vf)
    if args.no_vision:
        vis_table[NP:] = 0.0
    vis_mlp = 'vis_fc1.weight' in sd
    vpd = int(sd['vis_fc2.weight'].shape[0]) if vis_mlp else (int(sd['vis_proj.weight'].shape[0]) if 'vis_proj.weight' in sd else 32)
    hold_dim = int(sd['hold_table'].shape[1]) if 'hold_table' in sd else 0
    hold_table = None
    if hold_dim > 0:
        raw = np.load(tdir / 'hold_size_feats.npy').astype(np.float32)
        assert len(raw) == n_gp
        if hold_dim == 3:
            area, diam, border = raw[:, 0], raw[:, 1], raw[:, 4]
            empty = (area <= 0).astype(np.float32)
            ld = np.where(empty > 0, 0.0, (np.log(np.maximum(diam, 0.2)) - 1.5) / 0.5)
            hf = np.stack([ld.astype(np.float32), border, empty], 1).astype(np.float32)
        else:
            hf = raw * np.array([1 / 25.0, 1 / 5.0, 1 / 5.0, 1 / 5.0, 1.0, 1.0], dtype=np.float32)
        hold_table = torch.zeros(NP + n_gp, hold_dim)
        hold_table[:NP] = sd['hold_table']
        hold_table[NP:] = torch.from_numpy(hf)
        if args.no_vision:
            hold_table[NP:] = 0.0
    dim_inf = int(sd['cls'].shape[-1]) if 'cls' in sd else 128
    layers_inf = (max(int(k.split('.')[1]) for k in sd if k.startswith('blocks.')) + 1) if any(k.startswith('blocks.') for k in sd) else 4
    model = SetEncoder(dim=dim_inf, layers=layers_inf, heads=4, dropout=0.1, ff_mult=4, use_ids=not args.no_ids, pool='cls_mean',
                       swiglu=True, emb_norm=True, attnres=True, use_mask_flag=True,
                       n_placements=NP + n_gp, n_sets=(2 if args.no_ids else NS + 2), vision_table=vis_table,
                       vis_proj_dim=vpd, hold_table=hold_table,
                       hold_film=bool('hold_film.2.weight' in sd), vis_mlp=vis_mlp).to(device)
    cur = model.state_dict(); new_sd = {}
    for k, v in cur.items():
        if k == 'pid_emb.weight':
            w = torch.zeros_like(v); w[:NP] = sd[k][:NP]
            if args.unknown == 'mean':
                w[NP:] = sd[k][:NP].mean(0)
            new_sd[k] = w
        elif k == 'set_emb.weight':
            w = torch.zeros_like(v); w[:NS] = sd[k][:NS]
            if args.unknown == 'mean':
                w[NS:] = sd[k][:NS].mean(0)
            new_sd[k] = w
        elif k == 'vis_table':
            new_sd[k] = vis_table
        elif k == 'hold_table':
            new_sd[k] = hold_table
        elif k in sd and sd[k].shape == v.shape:
            new_sd[k] = sd[k]
        else:
            raise RuntimeError(f'unmatched {k}')
    model.load_state_dict(new_sd); model.eval()

    ds = KilterDataset('test', 5, 'sqrtlog', data_dir=str(tdir), geom_radius=args.geom_radius)
    dl = DataLoader(ds, batch_size=512, collate_fn=KilterDataset.collate)
    P, Y, V = [], [], []
    for b in dl:
        b = {k: v.to(device) for k, v in b.items()}
        ids = b['ids'].clone()
        if args.no_vision:
            ids[..., 0] = NP       # all unknown -> unknown row, vis zero
            ids[..., 2] = 0 if args.no_ids else NS
        else:
            local_pid = ids[..., 0].clone()
            ids[..., 0] = NP + local_pid   # row NP+i has zero pid_emb and grasshopper vision feature
            ids[..., 2] = 0 if args.no_ids else NS
        p, _, _ = model(b['tf'], ids, b['cfeat'], b['aidx'], b['ascal'], b['mask'])
        P.append(p.cpu().numpy()); Y.append(b['y'].cpu().numpy()); V.append(b['v'].cpu().numpy())
    p, y, v = np.concatenate(P), np.concatenate(Y), np.concatenate(V)
    m = metrics(p, y, v)
    bias = float((p - y).mean())
    corr = float(np.corrcoef(p, y)[0, 1]) if len(p) > 2 else 0.0
    if len(p) > 2:
        slope, intercept = np.polyfit(p, y, 1)
        mae_lin = float(np.abs(slope * p + intercept - y).mean())
    else:
        slope = intercept = 0.0; mae_lin = 0.0
    st = pd.read_parquet(tdir / 'samples.parquet')
    tr = st[(st.split == 'train') & (st.label_valid == 1) & (st.ascensionist_count >= 5)]
    mean_base = float(np.abs(y - tr.difficulty_average.mean()).mean())
    print(f'[{args.tag} {args.unknown}{" novis" if args.no_vision else " vis"}] ZERO-SHOT test mae {m["mae"]:.4f} '
          f'(n={len(y)}) | mean baseline {mean_base:.4f} | bias {bias:+.3f} corr {corr:.3f} '
          f'slope {slope:.3f} mae_affine {mae_lin:.4f}', flush=True)
    row = dict(tag=args.tag, mode='novis' if args.no_vision else 'vis', unknown=args.unknown,
               test_mae=round(float(m['mae']), 4), exact_v=round(float(m['exact_v']), 4),
               within1_v=round(float(m['within1_v']), 4), mean_baseline=round(mean_base, 4), n=int(len(y)),
               bias=round(bias, 3), corr=round(corr, 3), slope=round(float(slope), 3), mae_affine=round(mae_lin, 4))
    pd.DataFrame([row]).to_csv(ROOT / 'results/unseen_board_results.csv', mode='a',
                               header=not (ROOT / 'results/unseen_board_results.csv').exists(), index=False)

if __name__ == '__main__':
    main()
