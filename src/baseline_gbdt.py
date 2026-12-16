"""First tabular baseline: geometry features from parsed hold sets -> difficulty_average.

Purpose: validate the data pipeline end to end, get a number to beat.
Features are leakage-free (no hold-difficulty aggregates, no ascension count / quality).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'processed'


def build_features(climbs, samples, tok):
    off = tok['offsets']; X = tok['x_in']; Y = tok['y_in']; R = tok['role']; S = tok['set_id']
    rows = []
    for ci in samples.climb_idx.to_numpy():
        a, b = off[ci], off[ci + 1]
        x = X[a:b].astype(np.float64); y = Y[a:b].astype(np.float64)
        r = R[a:b]; s = S[a:b]
        h = r == 1
        f = r == 3
        hx, hy = x[h], y[h]
        n = len(x); nh = int(h.sum()); nf = int(f.sum())
        w = x.max() - x.min(); hgt = y.max() - y.min()
        if nh >= 2:
            d = np.sqrt((hx[:, None] - hx[None, :]) ** 2 + (hy[:, None] - hy[None, :]) ** 2)
            np.fill_diagonal(d, np.inf)
            nn = d.min(1)
            max_pair = d[d < np.inf].max()
            # y-sorted consecutive reaches
            sy = np.sort(hy)
            gaps = np.diff(sy)
            max_gap = gaps.max() if len(gaps) else 0.0
            sum_gap = gaps.sum()
            gap_over_60 = int((gaps > 60).sum())
        else:
            nn = np.array([0.0]); max_pair = 0.0; max_gap = 0.0; sum_gap = 0.0; gap_over_60 = 0
        if nf >= 1 and nh >= 1:
            fd = np.sqrt((hx[:, None] - x[f][None, :]) ** 2 + (hy[:, None] - y[f][None, :]) ** 2)
            foot_dist = fd.min(1).mean()
        else:
            foot_dist = 0.0
        rows.append(dict(
            n_holds=n, n_hand=nh, n_foot=nf, n_start=int((r == 0).sum()), n_finish=int((r == 2).sum()),
            set_screw=int((s == 1).sum()) if s.max() >= 1 else 0,
            w=w, h=hgt, area=w * hgt, cx=x.mean(), cy=y.mean(), xstd=x.std(), ystd=y.std(),
            y_min=y.min(), y_max=y.max(), x_min=x.min(), x_max=x.max(),
            nn_mean=nn.mean(), nn_max=nn.max(), nn_min=nn.min(), max_pair=max_pair,
            max_gap=max_gap, sum_gap=sum_gap, gap_over_60=gap_over_60,
            foot_dist=foot_dist, hand_density=nh / max(w * hgt, 1.0),
            foot_per_hand=nf / max(nh, 1),
            top10_hand_frac=float(np.mean(hy >= np.quantile(y, 0.9))) if nh else 0.0,
        ))
    fdf = pd.DataFrame(rows)
    fdf['angle'] = samples.angle.to_numpy()
    # physics-ish: world vertical/horizontal decomposition of hand coordinates
    th = np.deg2rad(fdf.angle.to_numpy())
    fdf['cy_world'] = fdf.cy * np.cos(th)
    fdf['cy_normal'] = fdf.cy * np.sin(th)
    fdf['max_gap_world'] = fdf.max_gap * np.cos(th)
    return fdf


def main():
    climbs = pd.read_parquet(OUT / 'climbs.parquet')
    samples = pd.read_parquet(OUT / 'samples.parquet')
    tok = np.load(OUT / 'tokens.npz')
    u = samples[samples.usable == 1].reset_index(drop=True)
    print('usable samples:', len(u))
    F = build_features(climbs, u, tok)
    y = u.difficulty_average.to_numpy()
    split = u.split.to_numpy()

    tr, va, te = split == 'train', split == 'val', split == 'test'
    feats = list(F.columns)
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=60, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1, random_state=0)
    model.fit(F[tr], y[tr])
    # V-grade mapping (format "V3" -> 3)
    gmap = dict(zip(u.grade_id, u.v_grade.str.extract(r'V(\d+)')[0].astype(float)))
    v_of = lambda gid: np.array([gmap[int(g)] for g in np.clip(gid, 10, 33)])
    yv = v_of(np.rint(y))
    for name, m in [('train', tr), ('val', va), ('test', te)]:
        p = model.predict(F[m]); t = y[m]
        mae = np.abs(p - t).mean()
        m1 = np.mean(np.rint(p) == np.rint(t))
        m1d = np.mean(np.abs(np.rint(p) - np.rint(t)) <= 1)
        pv = v_of(np.clip(np.rint(p), 10, 33)); tv = yv[m]
        print(f'{name:5s} n={m.sum():6d}  MAE={mae:.3f}  exact_id={m1:.3f}  within1_id={m1d:.3f}  '
              f'exact_V={np.mean(pv == tv):.3f}  within1_V={np.mean(np.abs(pv - tv) <= 1):.3f}')
    # constant baseline
    pbar = np.full_like(y[te], y[tr].mean())
    print('mean baseline test MAE:', np.abs(pbar - y[te]).mean().round(3))
    # per-angle test MAE (top angles)
    pte = model.predict(F[te]); tte = y[te]; atte = u.angle.to_numpy()[te]
    df = pd.DataFrame({'angle': atte, 'ae': np.abs(pte - tte)})
    print('per-angle test MAE:', df.groupby('angle').ae.agg(['count', 'mean']).sort_values('count', ascending=False).head(6).round(3).to_dict('index'))


if __name__ == '__main__':
    main()
