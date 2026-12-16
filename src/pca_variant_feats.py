"""PCA variants of hybrid DINOv2+DINOv3 maskmean features, fit excluding a target LOO board."""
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
                                     np.load(d / 'vision_dino3_maskmean.npy')], 1)).astype(np.float32)
        for d in DIRS]

for ncomp, excl_idx, fname in [(64, 5, 'vision_hybrid_pca64.npy'),
                                (256, 5, 'vision_hybrid_pca256.npy'),
                                (128, 4, 'vision_hybrid_pca128_nodecoy.npy')]:
    train = np.concatenate([data[i] for i in range(len(DIRS)) if i != excl_idx], 0)
    pca = PCA(n_components=ncomp, random_state=0).fit(train)
    ev = float(pca.explained_variance_ratio_.sum())
    for i, d in enumerate(DIRS):
        np.save(d / fname, pca.transform(data[i]).astype(np.float32))
    print(fname, 'ncomp', ncomp, 'explained', round(ev, 3), flush=True)
