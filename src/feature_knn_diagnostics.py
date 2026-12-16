"""kNN diagnostics: are DINO hold features polluted by board identity, color, or board position?
Measures (all 5-fold / leave-one-board-out):
- kNN board classification accuracy (cosine k=15)
- kNN log-size regression R2 (within-board CV and leave-one-board-out)
- ridge R2 predicting color stats (mean RGB, saturation, brightness) from features
- ridge R2 predicting normalized board position x,y from features (within board)
- Mantel-style correlation of pairwise feature distance with color distance
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
BOARDS = [('kilter', ROOT / 'data/processed_v2'), ('tension9', ROOT / 'data/cross/tension/processed'),
          ('tension10', ROOT / 'data/cross/tension10/processed'), ('tension11', ROOT / 'data/cross/tension11/processed'),
          ('decoy', ROOT / 'data/cross/decoy/processed'), ('grasshopper', ROOT / 'data/cross/grasshopper/processed'),
          ('soill', ROOT / 'data/cross/soill/processed'), ('touchstone', ROOT / 'data/cross/touchstone/processed')]
FEATS = ['vision_dino.npy', 'vision_dino_maskmean.npy', 'vision_dino3_cls.npy', 'vision_dino3_maskmean.npy',
         'vision_concat_maskmean.npy']


def norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def cv_r2_ridge(X, y, alpha=10):
    kf = KFold(5, shuffle=True, random_state=0); pr = np.zeros_like(y)
    for tr, te in kf.split(X):
        pr[te] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[te])
    return float(1 - ((pr - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def knn_board_acc(X, yb, k=15):
    kf = KFold(5, shuffle=True, random_state=0); pred = np.zeros_like(yb)
    for tr, te in kf.split(X):
        nn = NearestNeighbors(n_neighbors=k, metric='cosine').fit(X[tr])
        idx = nn.kneighbors(X[te], return_distance=False)
        for i, row in enumerate(idx):
            vals, cnt = np.unique(yb[tr][row], return_counts=True)
            pred[te[i]] = vals[cnt.argmax()]
    return float((pred == yb).mean())


def main():
    data = {}
    for name, d in BOARDS:
        z = np.load(d / 'hold_patches96_clean.npz')['rgb']
        mask = np.abs(z.astype(np.int16) - 115).max(-1) > 12
        n = len(z)
        color = np.zeros((n, 5), dtype=np.float32)
        for i in range(n):
            m = mask[i]
            if m.any():
                px = z[i][m].astype(np.float32) / 255.0
                color[i, :3] = px.mean(0)
                mx = px.max(1); mn = px.min(1)
                color[i, 3] = float(np.mean((mx - mn) / (mx + 1e-6)))  # saturation
                color[i, 4] = float(px.mean())
            else:
                px = z[i].reshape(-1, 3).astype(np.float32) / 255.0
                color[i, :3] = px.mean(0); color[i, 3] = 0; color[i, 4] = px.mean()
        pl = pd.read_csv(d / 'placements.csv')
        xy = pl[['x', 'y']].to_numpy(dtype=np.float32) if {'x', 'y'}.issubset(pl.columns) else np.zeros((n, 2), np.float32)
        # normalize position to [-1,1] per board
        xyn = np.zeros_like(xy)
        for j in range(2):
            lo, hi = xy[:, j].min(), xy[:, j].max()
            xyn[:, j] = 2 * (xy[:, j] - lo) / max(hi - lo, 1e-6) - 1
        size = np.load(d / 'hold_size_feats.npy')[:, 1]
        data[name] = dict(color=color, xy=xyn, size=size, empty=(mask.sum((1, 2)) == 0))
    for sub in [1]:
        pass
    results = {}
    for fn in FEATS:
        mats = []
        for name, d in BOARDS:
            p = d / fn
            if not p.exists():
                mats = None; break
            mats.append(np.load(p))
        if mats is None:
            continue
        X = norm(np.concatenate(mats, 0).astype(np.float32))
        yb = np.concatenate([np.full(len(m), bi) for bi, m in enumerate(mats)])
        color = np.concatenate([data[n]['color'] for n, _ in BOARDS], 0)
        xy = np.concatenate([data[n]['xy'] for n, _ in BOARDS], 0)
        size = np.concatenate([data[n]['size'] for n, _ in BOARDS], 0)
        empty = np.concatenate([data[n]['empty'] for n, _ in BOARDS], 0)
        ok = (~empty) & (size > 0)
        board_acc = knn_board_acc(X[::2], yb[::2], k=15)
        # within-board kNN size R2 (median of neighbors) and ridge color/pos
        ks = 15
        # cross-board LOO-board size R2 by kNN
        preds = np.zeros(len(X)); cnt = 0
        for bi, (name, _) in enumerate(BOARDS):
            te = yb == bi; tr = ~te & ok
            te_ok = te & ok
            if te_ok.sum() == 0: continue
            nn = NearestNeighbors(n_neighbors=ks, metric='cosine').fit(X[tr])
            _, idx = nn.kneighbors(X[te_ok])
            # need mapping from tr indices to sizes; tr positions = np.nonzero(tr)[0]
            tr_pos = np.nonzero(tr)[0]
            preds[te_ok] = np.median(np.log(size[tr_pos[idx]]), axis=1)
            cnt += te_ok.sum()
        true_all = np.log(size[ok]); pred_all = preds[ok]
        size_loo_r2 = float(1 - ((pred_all - true_all) ** 2).sum() / ((true_all - true_all.mean()) ** 2).sum())
        # within-board ridge/kNN metrics
        col_r2 = []; pos_r2 = []
        for bi, (name, d) in enumerate(BOARDS):
            m = yb == bi
            Xb = X[m].astype(np.float64)
            for j in range(5):
                col_r2.append(cv_r2_ridge(Xb, color[m, j].astype(np.float64)))
            for j in range(2):
                pos_r2.append(cv_r2_ridge(Xb, xy[m, j].astype(np.float64)))
        # Mantel-like pairwise distance correlation within first board each? global sample 1500 pairs
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(X), size=(4000, 2))
        keep = idx[:, 0] != idx[:, 1]; idx = idx[keep]
        fdist = 1 - (X[idx[:, 0]] * X[idx[:, 1]]).sum(1)
        cdist = np.abs(color[idx[:, 0], :3] - color[idx[:, 1], :3]).mean(1)
        mantel_c = float(np.corrcoef(fdist, cdist)[0, 1])
        # same-board vs cross-board feature distance
        same_b = yb[idx[:, 0]] == yb[idx[:, 1]]
        results[fn] = dict(
            board_knn_acc=round(board_acc, 3), board_majority=round(float(np.bincount(yb[::2]).max() / len(yb[::2])), 3),
            size_knn_loo_r2=round(size_loo_r2, 3), size_knn_loo_n=int(cnt),
            color_ridge_r2={nm: round(float(np.mean(col_r2[j::5])), 3) for j, nm in enumerate(['R', 'G', 'B', 'sat', 'bright'])},
            pos_ridge_r2={nm: round(float(np.mean(pos_r2[j::2])), 3) for j, nm in enumerate(['x', 'y'])},
            mantel_feat_vs_color=round(mantel_c, 3),
            feat_dist_same_board=round(float(fdist[same_b].mean()), 3),
            feat_dist_cross_board=round(float(fdist[~same_b].mean()), 3),
        )
        print(fn, json.dumps(results[fn]), flush=True)
    (ROOT / 'results/feature_knn_diagnostics.json').write_text(json.dumps(results, indent=1))
    print('saved results/feature_knn_diagnostics.json')

if __name__ == '__main__':
    main()
