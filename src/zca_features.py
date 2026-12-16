"""Per-board ZCA whitening of vision features (unsupervised, uses only the board's own images)."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / 'data/processed_v2', ROOT / 'data/cross/tension/processed',
        ROOT / 'data/cross/tension10/processed', ROOT / 'data/cross/tension11/processed',
        ROOT / 'data/cross/decoy/processed', ROOT / 'data/cross/grasshopper/processed',
        ROOT / 'data/cross/soill/processed', ROOT / 'data/cross/touchstone/processed']

for fn in ['vision_hybrid_pca128.npy', 'vision_dino_maskmean.npy']:
    for d in DIRS:
        X = np.load(d / fn).astype(np.float64)
        mu = X.mean(0, keepdims=True)
        Xc = X - mu
        cov = Xc.T @ Xc / max(len(X) - 1, 1)
        lam = 0.05 * np.trace(cov) / cov.shape[0]
        w, V = np.linalg.eigh(cov + lam * np.eye(cov.shape[0]))
        W = (V * (1.0 / np.sqrt(np.maximum(w, 1e-8)))) @ V.T
        Z = (Xc @ W).astype(np.float32)
        np.save(d / fn.replace('.npy', '_zca.npy'), Z)
    print('saved zca for', fn, flush=True)
