"""Fit final-release PCA-128 on all 8 image-backed boards and save per-board features + PCA transform."""
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / 'data/processed_v2', ROOT / 'data/cross/tension/processed',
        ROOT / 'data/cross/tension10/processed', ROOT / 'data/cross/tension11/processed',
        ROOT / 'data/cross/decoy/processed', ROOT / 'data/cross/grasshopper/processed',
        ROOT / 'data/cross/soill/processed', ROOT / 'data/cross/touchstone/processed']

def board_znorm(x):
    return (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-5)

data = [board_znorm(np.concatenate([np.load(d / 'vision_dino_maskmean.npy'),
                                     np.load(d / 'vision_dino3_maskmean.npy')], 1)).astype(np.float32) for d in DIRS]
X = np.concatenate(data, 0)
pca = PCA(n_components=128, random_state=0).fit(X)
for d, x in zip(DIRS, data):
    np.save(d / 'vision_hybrid_pca128_all.npy', pca.transform(x).astype(np.float32))
out = ROOT / 'release'
out.mkdir(exist_ok=True)
np.savez(out / 'pca128_hybrid.npz', mean=pca.mean_.astype(np.float32),
         components=pca.components_.astype(np.float32),
         explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32))
print('PCA128 all: explained var', round(float(pca.explained_variance_ratio_.sum()), 4),
      'features saved; transform release/pca128_hybrid.npz')
