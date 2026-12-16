"""Color-direction erasure: fit linear color probes on training boards (excluding grasshopper target),
project features orthogonally onto the complement of the color-probe subspace, and save *_decolor.npy.
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
BOARDS = [('kilter', ROOT / 'data/processed_v2'), ('tension9', ROOT / 'data/cross/tension/processed'),
          ('tension10', ROOT / 'data/cross/tension10/processed'), ('tension11', ROOT / 'data/cross/tension11/processed'),
          ('decoy', ROOT / 'data/cross/decoy/processed'), ('grasshopper', ROOT / 'data/cross/grasshopper/processed'),
          ('soill', ROOT / 'data/cross/soill/processed'), ('touchstone', ROOT / 'data/cross/touchstone/processed')]
TARGET = 5  # grasshopper
FEATURES = ['vision_dino_maskmean.npy', 'vision_dino.npy', 'vision_dino3_maskmean.npy', 'vision_hybrid_pca128.npy']


def color_stats(d):
    z = np.load(d / 'hold_patches96_clean.npz')['rgb']
    mask = np.abs(z.astype(np.int16) - 115).max(-1) > 12
    n = len(z); c = np.zeros((n, 5), np.float32)
    for i in range(n):
        m = mask[i]
        px = (z[i][m] if m.any() else z[i].reshape(-1, 3)).astype(np.float32) / 255.0
        c[i, :3] = px.mean(0)
        mx = px.max(1); mn = px.min(1)
        c[i, 3] = float(np.mean((mx - mn) / (mx + 1e-6)))
        c[i, 4] = float(px.mean())
    return c


def cv_r2(X, y, alpha=10):
    kf = KFold(5, shuffle=True, random_state=0); pr = np.zeros_like(y)
    for tr, te in kf.split(X):
        pr[te] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[te])
    return float(1 - ((pr - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main():
    colors = [color_stats(d) for _, d in BOARDS]
    for fn in FEATURES:
        mats = [np.load(d / fn).astype(np.float32) for _, d in BOARDS]
        if not all(m is not None for m in mats):
            continue
        Xtr = np.concatenate([mats[i] for i in range(len(BOARDS)) if i != TARGET], 0)
        Ctr = np.concatenate([colors[i] for i in range(len(BOARDS)) if i != TARGET], 0)
        mu = Xtr.mean(0, keepdims=True)
        Xc = Xtr - mu
        # standardize color targets so bright/color directions balanced
        cmu = Ctr.mean(0); csd = Ctr.std(0) + 1e-6
        Yc = (Ctr - cmu) / csd
        W = np.zeros((Xc.shape[1], Yc.shape[1]), dtype=np.float64)
        reg = 1.0
        XtX = Xc.T @ Xc + reg * np.eye(Xc.shape[1])
        for j in range(Yc.shape[1]):
            W[:, j] = np.linalg.solve(XtX, Xc.T @ Yc[:, j])
        # orthonormal basis of color subspace
        Q, _ = np.linalg.qr(W)
        # retain rank of W (all 5 dirs; QR gives D x 5)
        P = np.eye(X.shape[1] if False else Xc.shape[1]) - Q @ Q.T
        mats2 = []
        for i, m in enumerate(mats):
            mcp = ((m - mu) @ P).astype(np.float32)
            np.save(BOARDS[i][1] / fn.replace('.npy', '_decolor.npy'), mcp)
            mats2.append(mcp)
        # diagnostic: ridge predicting original color stats (on grasshopper target, and overall 5fold on target)
        cg = colors[TARGET]; Xg = mats2[TARGET].astype(np.float64)
        r2_target = {nm: round(cv_r2(Xg, cg[:, j].astype(np.float64)), 3)
                     for j, nm in enumerate(['R', 'G', 'B', 'sat', 'bright'])}
        Xorig_g = mats[TARGET].astype(np.float64)
        r2_orig = {nm: round(cv_r2(Xorig_g, cg[:, j].astype(np.float64)), 3)
                   for j, nm in enumerate(['R', 'G', 'B', 'sat', 'bright'])}
        # variance removed per board
        removed = float(np.mean([1 - np.linalg.norm((m - mu) @ P) ** 2 / (np.linalg.norm(m - mu) ** 2 + 1e-9)
                                 for m in mats]))
        print(fn, '->_decolor', 'var_removed', round(removed, 3), 'grasshopper color R2 orig', r2_orig,
              'after', r2_target, flush=True)


if __name__ == '__main__':
    main()
