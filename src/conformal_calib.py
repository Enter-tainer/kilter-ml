"""Split conformal calibration (global / per-asc-bucket / asymmetric) for the NLL+asc model."""
import json
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from dataset import KilterDataset
from models import SetEncoder
from calibration import collect

ROOT = Path(__file__).resolve().parents[1]
LEVELS = [0.5, 0.8, 0.9, 0.95]
BUCKETS = [(5, 10), (10, 25), (25, 100), (100, 1e9)]


def q_conformal(scores, level):
    n = len(scores)
    k = min(max(int(np.ceil((n + 1) * level)), 1), n)
    return float(np.sort(scores)[k - 1])


def main():
    ck = torch.load(ROOT / 'ckpt/final_v2_nll_asc_s0.pt', map_location='cpu')
    sd = ck['enc'] if isinstance(ck, dict) and 'enc' in ck else ck
    NP = sd['pid_emb.weight'].shape[0]; NS = sd['set_emb.weight'].shape[0]
    cdim = sd['glob_proj.weight'].shape[1] - 33
    model = SetEncoder(dim=128, layers=4, heads=4, dropout=0.1, ff_mult=4, use_ids=True, pool='cls_mean',
                       swiglu=True, emb_norm=True, attnres=True, use_mask_flag=True, nll=True,
                       n_placements=NP, n_sets=NS, cfeat_dim=cdim)
    model.load_state_dict(sd)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model.to(dev).eval()
    outs = {}
    for split in ['val', 'test']:
        ds = KilterDataset(split, 5, 'sqrtlog', data_dir=str(ROOT / 'data/processed_v2'), asc_feat=(cdim == 7))
        dl = DataLoader(ds, batch_size=512, collate_fn=KilterDataset.collate)
        o = collect(model, dl, dev)
        o['asc'] = ds.df.ascensionist_count.to_numpy()
        o['ae'] = np.abs(o['pred'] - o['y'])
        o['res'] = o['y'] - o['pred']
        outs[split] = o
    va, te = outs['val'], outs['test']
    n = len(te['ae'])
    rows = []

    def summarize(name, cov, widths):
        return dict(name=name, cov={str(l): round(float(cov[l].mean()), 4) for l in LEVELS},
                    width90=round(float(np.mean(widths)), 3))

    # 1) global symmetric split conformal
    cov = {}; widths = np.zeros(n)
    for l in LEVELS:
        q = q_conformal(va['ae'], l)
        cov[l] = te['ae'] <= q
        if l == 0.9:
            widths[:] = 2 * q
    rows.append(summarize('global_symmetric', cov, widths))

    # 2) per-asc-bucket symmetric split conformal
    cov = {l: np.zeros(n, dtype=bool) for l in LEVELS}; widths = np.zeros(n)
    for lo, hi in BUCKETS:
        mv = (va['asc'] >= lo) & (va['asc'] < hi)
        mt = (te['asc'] >= lo) & (te['asc'] < hi)
        for l in LEVELS:
            q = q_conformal(va['ae'][mv], l)
            cov[l][mt] = te['ae'][mt] <= q
            if l == 0.9:
                widths[mt] = 2 * q
    rows.append(summarize('bucket_symmetric', cov, widths))
    bucket_cov90 = cov[0.9].copy()

    # 3) per-asc-bucket asymmetric CQR-style split conformal
    cov = {l: np.zeros(n, dtype=bool) for l in LEVELS}; widths = np.zeros(n)
    for lo, hi in BUCKETS:
        mv = (va['asc'] >= lo) & (va['asc'] < hi)
        mt = (te['asc'] >= lo) & (te['asc'] < hi)
        rv = va['res'][mv]
        for l in LEVELS:
            a = (1 - l) / 2
            ql = float(np.quantile(rv, a)); qh = float(np.quantile(rv, 1 - a))
            scores = np.maximum(ql - rv, rv - qh)
            q_adj = q_conformal(scores, l)
            cov[l][mt] = (te['res'][mt] >= ql - q_adj) & (te['res'][mt] <= qh + q_adj)
            if l == 0.9:
                widths[mt] = (qh - ql) + 2 * q_adj
    rows.append(summarize('bucket_asymmetric', cov, widths))

    # 4) Laplace b reference (what the model's own scale gives)
    k90 = -np.log(0.1)
    cov = {l: te['ae'] <= (-np.log(1 - l)) * te['b'] for l in LEVELS}
    rows.append(summarize('laplace_b', cov, 2 * k90 * te['b']))

    print(json.dumps(rows, indent=1))
    print('\n90% coverage by asc bucket: laplace_b vs bucket_conformal')
    for lo, hi in BUCKETS:
        mt = (te['asc'] >= lo) & (te['asc'] < hi)
        print(f'  asc[{lo:.0f},{hi:.0f}) n={int(mt.sum())}: '
              f'laplace_b {np.mean(te["ae"][mt] <= k90 * te["b"][mt]):.3f}  '
              f'bucket_sym {bucket_cov90[mt].mean():.3f}')
    json.dump(rows, open(ROOT / 'results/conformal_calib.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
