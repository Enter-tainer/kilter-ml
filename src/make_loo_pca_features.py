"""PCA-128 hybrid features for each LOO target: PCA fit on the 7 other boards' board-z-normalized
concat(DINOv2 maskmean, DINOv3 maskmean). Saves vision_hybrid_pca128_loo{idx}.npy in every board dir."""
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
for t in range(len(DIRS)):
    if t == 5:
        fname = 'vision_hybrid_pca128.npy'  # already fit excluding grasshopper
        # still ensure copy exists under loo name
        for d in DIRS:
            np.save(d / 'vision_hybrid_pca128_loo5.npy', np.load(d / fname))
        print('loo5 reuse existing', flush=True)
        continue
    if t == 4:
        for d in DIRS:
            np.save(d / 'vision_hybrid_pca128_loo4.npy', np.load(d / 'vision_hybrid_pca128_nodecoy.npy'))
        print('loo4 reuse nodecoy', flush=True)
        continue
    train = np.concatenate([data[i] for i in range(len(DIRS)) if i != t], 0)
    pca = PCA(n_components=128, random_state=0).fit(train)
    for i, d in enumerate(DIRS):
        np.save(d / f'vision_hybrid_pca128_loo{t}.npy', pca.transform(data[i]).astype(np.float32))
    print('loo', t, 'PCA128 done, var', round(float(pca.explained_variance_ratio_.sum()), 3), flush=True)
