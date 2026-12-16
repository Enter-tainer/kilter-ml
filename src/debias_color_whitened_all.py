from pathlib import Path
import numpy as np, sys
from sklearn.decomposition import PCA
sys.path.insert(0, str(Path(__file__).resolve().parent))
from debias_color_features import BOARDS, color_stats, cv_r2
ROOT = Path(__file__).resolve().parents[1]
colors = [color_stats(d) for _, d in BOARDS]
for fn in ['vision_dino_maskmean.npy', 'vision_hybrid_pca128.npy']:
    mats = [np.load(d / fn).astype(np.float32) for _, d in BOARDS]
    X = np.concatenate(mats, 0)
    C = np.concatenate(colors, 0)
    ncomp = min(mats[0].shape[1], 256)
    pca = PCA(n_components=ncomp, whiten=True, random_state=0).fit(X)
    Z = pca.transform(X)
    Yc = (C - C.mean(0)) / (C.std(0) + 1e-6)
    W = np.linalg.solve(Z.T @ Z + 1e-2 * np.eye(ncomp), Z.T @ Yc)
    Q, _ = np.linalg.qr(W)
    P = np.eye(ncomp) - Q @ Q.T
    off = 0; r2_before = []; r2_after = []
    for i, m in enumerate(mats):
        n = len(m)
        Zi = pca.transform(m)
        Zp = (Zi @ P).astype(np.float32)
        np.save(BOARDS[i][1] / fn.replace('.npy', '_wdecolor_all.npy'), Zp)
        # per-board 5fold color R2 before/after
        for j in range(5):
            r2_before.append(cv_r2(m.astype(np.float64), colors[i][:, j].astype(np.float64)))
            r2_after.append(cv_r2(Zp.astype(np.float64), colors[i][:, j].astype(np.float64)))
    print(fn, 'all-board whiten-decolor mean color R2 before', round(float(np.mean(r2_before)), 3), 'after', round(float(np.mean(r2_after)), 3), flush=True)
