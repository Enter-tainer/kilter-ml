"""Evaluate zero-shot bias and label calibration cost on all 8 LOO boards.

For each LOO model: compute predictions on target test + train splits, then report:
- zero-shot MAE
- oracle bias-corrected MAE (subtract mean(pred-y) on test)
- k-label calibration: sample k labeled target climbs (train rows), estimate constant offset
  (and affine fit), apply to test; average over random draws.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Subset
from dataset import KilterDataset
from models import SetEncoder
from mix_train import BoardDataset
from train import GRADE_TO_V

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['kilter', 'tension9', 'tension10', 'tension11', 'decoy', 'grasshopper', 'soill', 'touchstone']
DIRS = [ROOT / 'data/processed_v2', ROOT / 'data/cross/tension/processed',
        ROOT / 'data/cross/tension10/processed', ROOT / 'data/cross/tension11/processed',
        ROOT / 'data/cross/decoy/processed', ROOT / 'data/cross/grasshopper/processed',
        ROOT / 'data/cross/soill/processed', ROOT / 'data/cross/touchstone/processed']
PLACES = [692, 303, 690, 690, 458, 466, 340, 648]
TOTAL = 4287


@torch.no_grad()
def predict(model, ds_wrapped, dev):
    dl = DataLoader(ds_wrapped, batch_size=512, collate_fn=KilterDataset.collate)
    P, Y = [], []
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        p, _, _ = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
        P.append(p.cpu().numpy()); Y.append(b['y'].cpu().numpy())
    return np.concatenate(P), np.concatenate(Y)


def v_metrics(pred, y):
    pid = np.clip(np.rint(pred), 10, 33).astype(int)
    tid = np.clip(np.rint(y), 10, 33).astype(int)
    pv = GRADE_TO_V[pid]; tv = GRADE_TO_V[tid]
    return float(np.mean(pv == tv)), float(np.mean(np.abs(pv - tv) <= 1))


def load_model(t, ckpt, target_dir, np_base, vision_file):
    sd = torch.load(ckpt, map_location='cpu')
    if isinstance(sd, dict) and 'enc' in sd:
        sd = sd['enc']
    vf = np.load(target_dir / vision_file).astype(np.float32)
    vf = (vf - vf.mean(0, keepdims=True)) / (vf.std(0, keepdims=True) + 1e-5)
    NP = np_base; n_gp = len(vf)
    vdim = int(sd['vis_table'].shape[1])
    vis_table = torch.zeros(NP + n_gp, vdim); vis_table[:NP] = sd['vis_table']; vis_table[NP:] = torch.from_numpy(vf)
    hold_dim = int(sd['hold_table'].shape[1]) if 'hold_table' in sd else 0
    hold_table = None
    if hold_dim > 0:
        raw = np.load(target_dir / 'hold_size_feats.npy').astype(np.float32)
        if hold_dim == 3:
            area, diam, border = raw[:, 0], raw[:, 1], raw[:, 4]
            empty = (area <= 0).astype(np.float32)
            ld = np.where(empty > 0, 0.0, (np.log(np.maximum(diam, 0.2)) - 1.5) / 0.5)
            hf = np.stack([ld.astype(np.float32), border, empty], 1).astype(np.float32)
        else:
            hf = raw * np.array([1 / 25.0, 1 / 5.0, 1 / 5.0, 1 / 5.0, 1.0, 1.0], dtype=np.float32)
        hold_table = torch.zeros(NP + n_gp, hold_dim)
        hold_table[:NP] = sd['hold_table']; hold_table[NP:] = torch.from_numpy(hf)
    vis_mlp = 'vis_fc1.weight' in sd
    vpd = int(sd['vis_fc2.weight'].shape[0]) if vis_mlp else (int(sd['vis_proj.weight'].shape[0]) if 'vis_proj.weight' in sd else 32)
    dim_inf = int(sd['cls'].shape[-1])
    layers_inf = max(int(k.split('.')[1]) for k in sd if k.startswith('blocks.')) + 1
    model = SetEncoder(dim=dim_inf, layers=layers_inf, heads=4, dropout=0.1, ff_mult=4, use_ids=False,
                       pool='cls_mean', swiglu=True, emb_norm=True, attnres=True, use_mask_flag=True,
                       n_placements=NP + n_gp, n_sets=2, vision_table=vis_table, vis_proj_dim=vpd,
                       hold_table=hold_table, hold_film=bool('hold_film.2.weight' in sd), vis_mlp=vis_mlp)
    cur = model.state_dict(); new_sd = {}
    for k, v in cur.items():
        if k == 'vis_table':
            new_sd[k] = vis_table
        elif k == 'hold_table':
            new_sd[k] = hold_table
        elif k in sd and sd[k].shape == v.shape:
            new_sd[k] = sd[k]
        else:
            raise RuntimeError(f'unmatched {k}')
    model.load_state_dict(new_sd)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt-pattern', default='ckpt/mix_loo_{name}_pca128_s0.pt')
    ap.add_argument('--vision-pattern', default='vision_hybrid_pca128_loo{t}.npy')
    ap.add_argument('--out', default='results/unseen_calibration_summary.csv')
    args = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng = np.random.default_rng(0)
    ks = [1, 2, 5, 10, 20, 50, 100]
    all_rows = []
    summary = {}
    for t, (name, d) in enumerate(zip(NAMES, DIRS)):
        npl = PLACES[t]; NP = TOTAL - npl
        ckpt = ROOT / args.ckpt_pattern.format(name=name, t=t)
        if not ckpt.exists():
            print('missing ckpt', ckpt); continue
        model = load_model(t, ckpt, d, NP, args.vision_pattern.format(t=t, name=name)).to(dev).eval()
        ds_tr = KilterDataset('train', 5, 'sqrtlog', data_dir=str(d))
        ds_te = KilterDataset('test', 5, 'sqrtlog', data_dir=str(d))
        tr_w = BoardDataset(ds_tr, NP, 0); te_w = BoardDataset(ds_te, NP, 0)
        p_tr, y_tr = predict(model, tr_w, dev)
        p_te, y_te = predict(model, te_w, dev)
        zero = float(np.abs(p_te - y_te).mean())
        bias = float((p_te - y_te).mean())
        oracle_bias = float(np.abs(p_te - bias - y_te).mean())
        sl, ic = np.polyfit(p_te, y_te, 1)
        oracle_aff = float(np.abs(sl * p_te + ic - y_te).mean())
        zex, zw1 = v_metrics(p_te, y_te)
        obex, obw1 = v_metrics(p_te - bias, y_te)
        row = dict(board=name, n_test=len(y_te), n_train=len(y_tr), zero_shot=round(zero, 4),
                   zero_exact_v=round(zex, 4), zero_within1_v=round(zw1, 4),
                   test_bias=round(bias, 3), corr=round(float(np.corrcoef(p_te, y_te)[0, 1]), 3),
                   oracle_bias_corrected=round(oracle_bias, 4),
                   oracle_bias_exact_v=round(obex, 4), oracle_bias_within1_v=round(obw1, 4),
                   oracle_affine=round(oracle_aff, 4))
        # k-label calibration draws
        for k in ks:
            off_maes = []; aff_maes = []; off_ex = []; off_w1 = []; aff_ex = []; aff_w1 = []
            for _ in range(30):
                idx = rng.choice(len(y_tr), size=min(k, len(y_tr)), replace=False)
                b_est = np.mean(p_tr[idx] - y_tr[idx])
                off_maes.append(np.abs(p_te - b_est - y_te).mean())
                ex, w1 = v_metrics(p_te - b_est, y_te); off_ex.append(ex); off_w1.append(w1)
                if k >= 5:
                    X = np.stack([p_tr[idx], np.ones(len(idx))], 1)
                    coef = np.linalg.lstsq(X, y_tr[idx], rcond=None)[0]
                    a = np.clip(coef[0], 0.5, 1.5); b2 = coef[1]
                    pa = a * p_te + b2
                    aff_maes.append(np.abs(pa - y_te).mean())
                    ex, w1 = v_metrics(pa, y_te); aff_ex.append(ex); aff_w1.append(w1)
            row[f'off_k{k}'] = round(float(np.mean(off_maes)), 4)
            row[f'off_k{k}_exact_v'] = round(float(np.mean(off_ex)), 4)
            row[f'off_k{k}_within1_v'] = round(float(np.mean(off_w1)), 4)
            if aff_maes:
                row[f'aff_k{k}'] = round(float(np.mean(aff_maes)), 4)
                row[f'aff_k{k}_exact_v'] = round(float(np.mean(aff_ex)), 4)
                row[f'aff_k{k}_within1_v'] = round(float(np.mean(aff_w1)), 4)
        all_rows.append(row)
        print(name, json.dumps({kk: row[kk] for kk in ['zero_shot', 'test_bias', 'corr', 'oracle_bias_corrected', 'oracle_affine', 'off_k5', 'off_k20', 'off_k100', 'aff_k20'] if kk in row}), flush=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(ROOT / args.out, index=False)
    print('\nMEANS:')
    print(df[['zero_shot', 'oracle_bias_corrected', 'oracle_affine', 'off_k5', 'off_k20', 'off_k100', 'aff_k20']].mean().round(4).to_string())

if __name__ == '__main__':
    main()
