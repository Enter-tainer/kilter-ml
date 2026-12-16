"""Measure absolute physical hold size from the fixed-physical-scale 96x96 hold patches.

Patches from the layer artwork are either direct 96-px crops (physical scale = crop_px * edge_width / image_W)
or resized 8.5-in crops (Kilter). Clean patch background is neutral gray 115; anything differing from it is the
hold silhouette. Outputs per-placement [area_in2, eq_diam_in, bbox_w_in, bbox_h_in, border_frac, fg_frac]
and summary stats per board.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = 96
# (processed dir, physical crop inches, note)
BOARDS = [
    ('kilter_v2', ROOT / 'data/processed_v2', 8.5, 'resized 8.5 in crop'),
    ('tension9', ROOT / 'data/cross/tension/processed', 96 * 96 / 1080, '96 px of 1080 px / 96 in'),
    ('tension10', ROOT / 'data/cross/tension10/processed', 96 * 184 / 1461, '96 px of 1461 px / 184 in'),
    ('tension11', ROOT / 'data/cross/tension11/processed', 96 * 184 / 1461, '96 px of 1461 px / 184 in'),
    ('decoy', ROOT / 'data/cross/decoy/processed', 96 * 88 / 1080, '96 px of 1080 px / 88 in'),
    ('grasshopper', ROOT / 'data/cross/grasshopper/processed', 96 * 136 / 1080, '96 px of 1080 px / 136 in'),
    ('soill', ROOT / 'data/cross/soill/processed', 96 * 96 / 1080, '96 px of 1080 px / 96 in'),
    ('touchstone', ROOT / 'data/cross/touchstone/processed', 96 * 144 / 1080, '96 px of 1080 px / 144 in'),
]


def stats_summary(x):
    return dict(n=int(len(x)), median=round(float(np.median(x)), 2), p10=round(float(np.percentile(x, 10)), 2),
                p90=round(float(np.percentile(x, 90)), 2), min=round(float(x.min()), 2), max=round(float(x.max()), 2))


def main():
    summary = {}
    for name, d, crop_in, note in BOARDS:
        z = np.load(d / 'hold_patches96_clean.npz')
        rgb = z['rgb'].astype(np.int16)
        mask = np.abs(rgb - 115).max(-1) > 12
        n = len(mask)
        area_px = mask.sum((1, 2)).astype(np.float32)
        inch_per_px = crop_in / S
        area_in2 = area_px * inch_per_px ** 2
        eq_diam_in = 2 * np.sqrt(area_px / np.pi) * inch_per_px
        ys, xs = np.mgrid[0:S, 0:S]
        bbox_w = np.zeros(n); bbox_h = np.zeros(n); border = np.zeros(n)
        for i in range(n):
            m = mask[i]
            if not m.any():
                continue
            yy = ys[m]; xx = xs[m]
            bbox_w[i] = (xx.max() - xx.min() + 1) * inch_per_px
            bbox_h[i] = (yy.max() - yy.min() + 1) * inch_per_px
            border[i] = float(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
        feats = np.stack([area_in2, eq_diam_in, bbox_w, bbox_h, border, area_px / (S * S)], 1).astype(np.float32)
        np.save(d / 'hold_size_feats.npy', feats)
        valid = area_px > 0
        summary[name] = dict(
            crop_in=round(crop_in, 3), note=note, n=n, empty_masks=int((~valid).sum()),
            clipped_border_frac=round(float(border[valid].mean()), 3),
            area_in2=stats_summary(area_in2[valid]), eq_diam_in=stats_summary(eq_diam_in[valid]),
            bbox_w_in=stats_summary(bbox_w[valid]), bbox_h_in=stats_summary(bbox_h[valid]),
        )
        print(f"{name:11s} crop={crop_in:.2f}in n={n} empty={int((~valid).sum())} clipped={border[valid].mean():.3f} "
              f"eq_diam_in med={np.median(eq_diam_in[valid]):.2f} p10={np.percentile(eq_diam_in[valid],10):.2f} "
              f"p90={np.percentile(eq_diam_in[valid],90):.2f} | area_in2 med={np.median(area_in2[valid]):.2f}")
    (ROOT / 'results/hold_size_summary.json').write_text(json.dumps(summary, indent=1))
    print('saved results/hold_size_summary.json + hold_size_feats.npy in each processed dir')


if __name__ == '__main__':
    main()
