"""Precompute per-token geometric features + per-climb global features.

Outputs (data/processed/):
- token_feats.npy  float32 [n_tokens, 6]: x_m, y_m, d_nearest_hold, d_nearest_hand, d_nearest_foot, y_rank_norm
- climb_feats.npy  float32 [n_climbs, 6]: n_holds, n_hand, n_foot, bbox_w_m, bbox_h_m, mean_y_m
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__import__('os').environ.get('KILTER_OUT', ROOT / 'data' / 'processed'))
INCH = 0.0254


def main():
    tok = np.load(OUT / 'tokens.npz')
    off = tok['offsets']; pid = tok['placement']; role = tok['role']; sid = tok['set_id']
    x = tok['x_in'].astype(np.float32) * INCH
    y = tok['y_in'].astype(np.float32) * INCH
    n = len(off) - 1
    ntok = len(x)
    feats = np.zeros((ntok, 6), dtype=np.float32)
    cfeats = np.zeros((n, 6), dtype=np.float32)

    for ci in range(n):
        a, b = off[ci], off[ci + 1]
        xa = x[a:b]; ya = y[a:b]; ra = role[a:b]
        m = b - a
        d2 = (xa[:, None] - xa[None, :]) ** 2 + (ya[:, None] - ya[None, :]) ** 2
        np.fill_diagonal(d2, np.inf)
        d_all = np.sqrt(d2.min(1))
        d_all = np.where(np.isfinite(d_all), d_all, 0.0)
        hand = ra == 1
        if hand.any():
            d2h = d2[:, hand].copy()
            # if self is a hand, diagonal-inf already handles it; if not, no self in hand cols
            dh = np.sqrt(d2h.min(1))
            dh = np.where(np.isfinite(dh), dh, 0.0)
        else:
            dh = np.zeros(m, dtype=np.float32)
        foot = ra == 3
        if foot.any():
            d2f = d2[:, foot].copy()
            df = np.sqrt(d2f.min(1))
            df = np.where(np.isfinite(df), df, 0.0)
        else:
            df = np.zeros(m, dtype=np.float32)
        # rank by y within climb, 0..1
        order = np.argsort(np.argsort(ya))
        yrank = order / max(m - 1, 1)
        feats[a:b, 0] = xa; feats[a:b, 1] = ya
        feats[a:b, 2] = d_all; feats[a:b, 3] = dh; feats[a:b, 4] = df; feats[a:b, 5] = yrank
        cfeats[ci] = [m, int(hand.sum()), int(foot.sum()),
                      xa.max() - xa.min(), ya.max() - ya.min(), ya.mean()]

    np.save(OUT / 'token_feats.npy', feats)
    np.save(OUT / 'climb_feats.npy', cfeats)
    print('token_feats', feats.shape, 'climb_feats', cfeats.shape)
    print('token feat stats mean:', feats.mean(0).round(3), 'std:', feats.std(0).round(3))


if __name__ == '__main__':
    main()
