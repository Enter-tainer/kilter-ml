"""Whitened-space color direction erasure: PCA-whiten on training boards, fit linear color probes,
project out the color-probe subspace, save *_wdecolor.npy features."""
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from debias_color_features import BOARDS, TARGET, color_stats, cv_r2

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['vision_dino_maskmean.npy', 'vision_dino.npy', 'vision_hybrid_pca128.npy']
colors = [color_stats(d) for _, d in BOARDS]


def main():
    for fn in FEATURES:
        mats = [np.load(d / fn).astype(np.float32) for _, d in BOARDS]
        Xtr = np.concatenate([mats[i] for i in range(len(BOARDS)) if i != TARGET], 0)
        Ctr = np.concatenate([colors[i] for i in range(len(BOARDS)) if i != TARGET], 0)
        ncomp = min(mats[0].shape[1], 256)
        pca = PCA(n_components=ncomp, whiten=True, random_state=0).fit(Xtr)
        Ztr = pca.transform(Xtr)
        Yc = (Ctr - Ctr.mean(0)) / (Ctr.std(0) + 1e-6)
        # OLS color directions in whitened space (tiny ridge)
        W = np.linalg.solve(Ztr.T @ Ztr + 1e-2 * np.eye(ncomp), Ztr.T @ Yc)
        Q, _ = np.linalg.qr(W)
        P = np.eye(ncomp) - Q @ Q.T
        mats2 = []
        for i, m in enumerate(mats):
            Z = pca.transform(m)
            Zp = (Z @ P).astype(np.float32)
            np.save(BOARDS[i][1] / fn.replace('.npy', '_wdecolor.npy'), Zp)
            mats2.append(Zp)
        cg = colors[TARGET]
        r2_orig = {nm: round(cv_r2(mats[TARGET].astype(np.float64), cg[:, j].astype(np.float64)), 3)
                   for j, nm in enumerate(['R', 'G', 'B', 'sat', 'bright'])}
        r2_after = {nm: round(cv_r2(mats2[TARGET].astype(np.float64), cg[:, j].astype(np.float64)), 3)
                    for j, nm in enumerate(['R', 'G', 'B', 'sat', 'bright'])}
        Xtr2 = np.concatenate([mats2[i] for i in range(len(BOARDS)) if i != TARGET], 0).astype(np.float64)
        r2_tr = [round(cv_r2(Xtr2, Ctr[:, j].astype(np.float64)), 3) for j in range(5)]
        print(fn, 'whiten ncomp', ncomp, 'grasshopper R2 orig', r2_orig, 'after', r2_after,
              'train7 after', r2_tr, flush=True)


if __name__ == '__main__':
    main()
