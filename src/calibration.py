"""Uncertainty calibration for the NLL model + Boardsesh grade interval diagnostics."""
import json, sqlite3
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from dataset import KilterDataset
from models import SetEncoder

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def collect(model, dl, device):
    model.eval()
    P, B, G, Y, CI, A, V, CLS = [], [], [], [], [], [], [], []
    for b in dl:
        b = {k: v.to(device) for k, v in b.items()}
        p, logb, logits = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
        P.append(p.cpu().numpy()); B.append(torch.exp(logb.clamp(-5, 3)).cpu().numpy())
        G.append(b['grade'].cpu().numpy()); Y.append(b['y'].cpu().numpy())
        CI.append(b['climb_idx'].cpu().numpy()); A.append(b['angle'].cpu().numpy())
        V.append(b['v'].cpu().numpy()); CLS.append(torch.softmax(logits, -1).cpu().numpy())
    out = dict(pred=np.concatenate(P), b=np.concatenate(B), grade=np.concatenate(G), y=np.concatenate(Y),
               climb_idx=np.concatenate(CI), angle=np.concatenate(A), v=np.concatenate(V),
               cls=np.concatenate(CLS))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', default='ckpt/final_v2_nll_s0.pt')
    ap.add_argument('--out', default='results/calibration_v2_nll.json'); ap.add_argument('--npz', default='results/calibration_test_v2.npz')
    args = ap.parse_args()
    ck = torch.load(ROOT / args.ckpt, map_location='cpu')
    sd = ck['enc'] if isinstance(ck, dict) and 'enc' in ck else ck
    # infer n_placements/n_sets from ckpt weight shapes
    NP = sd['pid_emb.weight'].shape[0]; NS = sd['set_emb.weight'].shape[0]
    cgdim = sd['glob_proj.weight'].shape[1]; cfeat_dim = cgdim - 33; asc_feat = cfeat_dim == 7
    print('cfeat_dim', cfeat_dim, 'asc_feat', asc_feat)
    model = SetEncoder(dim=128, layers=4, heads=4, dropout=0.1, ff_mult=4, use_ids=True, pool='cls_mean',
                       swiglu=True, emb_norm=True, attnres=True, use_mask_flag=True, nll=True,
                       n_placements=NP, n_sets=NS, cfeat_dim=cfeat_dim)
    model.load_state_dict(sd)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    data_dir = str(ROOT / 'data/processed_v2')
    for split in ['val', 'test']:
        ds = KilterDataset(split, 5, 'sqrtlog', data_dir=data_dir, asc_feat=asc_feat)
        dl = DataLoader(ds, batch_size=512, collate_fn=KilterDataset.collate)
        o = collect(model, dl, device)
        err = o['pred'] - o['y']; ae = np.abs(err); b = o['b']
        print(f'\n== {split} n={len(ae)} MAE {ae.mean():.4f} | b mean {b.mean():.3f} median {np.median(b):.3f}')
        print('corr(b, |err|) %.3f' % np.corrcoef(b, ae)[0, 1])
        # nominal Laplace coverage
        for k, nom in [(0.693, 0.5), (1.0, 1 - np.exp(-1)), (1.609, 0.8), (2.0, 1 - np.exp(-2)),
                       (2.303, 0.9), (2.996, 0.95), (3.0, 1 - np.exp(-3))]:
            cov = np.mean(ae <= k * b)
            print(f'  ±{k:.3f}b nominal {nom:.3f}  empirical {cov:.3f}')
        # fit scale multiplier alpha (unweighted Laplace NLL) and coverage after recalibration
        alphas = np.linspace(0.4, 2.5, 211)
        nlls = [np.mean(np.log(a * b) + ae / (a * b)) for a in alphas]
        a_best = float(alphas[int(np.argmin(nlls))])
        print('NLL raw %.4f  alpha*=%.3f  NLL(alpha*) %.4f' % (nlls[np.argmin(np.abs(alphas - 1))], a_best, min(nlls)))
        b2 = b * a_best
        print('  after alpha: ±b %.3f (nom .632)  ±2b %.3f (nom .865)  ±3b %.3f (nom .950)' %
              (np.mean(ae <= b2), np.mean(ae <= 2 * b2), np.mean(ae <= 3 * b2)))
        # by asc bucket
        df = ds.df.reset_index(drop=True)
        asc = df.ascensionist_count.to_numpy()
        print('  corr(b, asc) %.3f  corr(|err|, asc) %.3f' % (np.corrcoef(b, asc)[0, 1], np.corrcoef(ae, asc)[0, 1]))
        print('  by asc count buckets:')
        for lo, hi in [(5, 10), (10, 25), (25, 100), (100, 1e9)]:
            m = (asc >= lo) & (asc < hi)
            if m.sum() > 50:
                print(f'   asc[{lo},{hi}) n={int(m.sum())} MAE {ae[m].mean():.3f} b {b[m].mean():.3f} cov±b {np.mean(ae[m] <= b[m]):.3f} cov±2b {np.mean(ae[m] <= 2*b[m]):.3f}')
        # Boardsesh interval diagnostics
        con = sqlite3.connect(ROOT / 'data/new_kilter1_grades.db')
        g = pd.read_sql_query('select climb_uuid, angle, grade_low, grade_high, confidence, ascensionist_count as gasc from board_climb_grades', con)
        con.close()
        c = pd.read_parquet(ROOT / 'data/processed_v2/climbs.parquet')[['climb_idx', 'uuid']]
        key = pd.DataFrame({'climb_idx': o['climb_idx'], 'angle': o['angle'], 'pred': o['pred'], 'y': o['y'], 'b': b})
        key = key.merge(c, on='climb_idx', how='left').merge(
            g, left_on=['uuid', 'angle'], right_on=['climb_uuid', 'angle'], how='left')
        ok = key.grade_low.notna() & key.grade_high.notna()
        k = key[ok]
        print(f'  Boardsesh intervals matched {ok.mean():.3f} (n={len(k)}); width mean {(k.grade_high-k.grade_low).mean():.2f}')
        print('   interval covers y %.3f' % np.mean((k.y >= k.grade_low) & (k.y <= k.grade_high)))
        print('   pred within interval %.3f; MAE(pred,mid) %.3f; MAE(mid,y) %.3f' % (
            np.mean((k.pred >= k.grade_low) & (k.pred <= k.grade_high)), np.abs(k.pred - (k.grade_low + k.grade_high) / 2).mean(),
            np.abs((k.grade_low + k.grade_high) / 2 - k.y).mean()))
        print('   corr(width, |err|) %.3f; corr(width, b) %.3f; corr(b, gasc) %.3f' % (
            np.corrcoef(k.grade_high - k.grade_low, np.abs(k.pred - k.y))[0, 1],
            np.corrcoef(k.grade_high - k.grade_low, k.b)[0, 1],
            np.corrcoef(k.b, k.gasc)[0, 1]))
        # coverage of model ±1.645*b (90%) compared to interval width
        print('   pred ±1.645b covers y %.3f vs interval covers y %.3f' % (
            np.mean(np.abs(k.pred - k.y) <= 1.645 * k.b), np.mean((k.y >= k.grade_low) & (k.y <= k.grade_high))))
        if split == 'test':
            np.savez(ROOT / args.npz, pred=o['pred'], b=b, y=o['y'], asc=asc)
            json.dump(dict(mae=float(ae.mean()), b_mean=float(b.mean()), alpha_best=a_best,
                           cov={str(k): float(np.mean(ae <= k * b)) for k in [1.0, 2.0, 3.0]},
                           asc_mae={f'{lo}-{hi}': float(ae[(asc >= lo) & (asc < hi)].mean()) for lo, hi in [(5, 10), (10, 25), (25, 100), (100, 1e9)]},
                           interval_cov_pred=float(np.mean((k.pred >= k.grade_low) & (k.pred <= k.grade_high))),
                           interval_cov_y=float(np.mean((k.y >= k.grade_low) & (k.y <= k.grade_high))),
                           corr_b_err=float(np.corrcoef(b, ae)[0, 1])),
                      open(ROOT / args.out, 'w'), indent=1)

if __name__ == '__main__':
    main()
