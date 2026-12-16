"""Extract clean per-placement 96x96 patches for Tension Board 2 layouts (10/11).

Adapted from make_tension_patches.py + dino_hold_feats.py cleanup for TB2
(product size 10: edges -92..92 x 0..144, four wood/plastic/expansion layers).
Usage: python make_tension_tb2_patches.py --layout 10
"""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / 'data/cross/tension_images'
CATALOG = ROOT / 'data/cross/catalog.db'
S = 96
GRAY = 115
# keep only one component: the hold body around the crop centre (TB2 art has a
# small transparent mounting hole exactly at each placement centre)
SEED_R = 14
MIN_KEEP = 30


def select_product_size(layout, xmin, xmax, ymin, ymax):
    hw = sqlite3.connect(CATALOG)
    ps = {r[0]: r for r in hw.execute(
        'select id, edge_left, edge_right, edge_bottom, edge_top from board_product_sizes where board_type=?',
        ('tension',))}
    sets_needed = {r[0] for r in hw.execute(
        "select distinct set_id from board_placements where board_type='tension' and layout_id=?",
        (layout,))}
    rows = hw.execute(
        "select product_size_id, set_id, image_filename from board_product_sizes_layouts_sets "
        "where board_type='tension' and layout_id=? and is_listed=1", (layout,)).fetchall()
    hw.close()
    by_size = {}
    for psid, sid, fn in rows:
        by_size.setdefault(psid, {})[sid] = fn
    candidates = []
    for psid, layers in sorted(by_size.items()):
        if psid not in ps:
            continue
        _, el, er, eb, et = ps[psid]
        covers = (el <= xmin and er >= xmax and eb <= ymin and et >= ymax)
        has_all = sets_needed.issubset(layers.keys())
        files_ok = all((IMG_DIR / fn).exists() for fn in layers.values())
        if covers and has_all and files_ok:
            candidates.append((psid, (el, er, eb, et), layers))
    if not candidates:
        raise RuntimeError(f'no product size covers holes/layers for layout {layout}')
    candidates.sort(key=lambda t: (t[1][1] - t[1][0]) * (t[1][3] - t[1][2]))
    return candidates[0]


def compose_layers(layers):
    canvas = None
    used = sorted(layers)
    for sid in used:
        a = np.array(Image.open(IMG_DIR / layers[sid]).convert('RGBA'), dtype=np.float32) / 255.0
        if canvas is None:
            canvas = np.zeros_like(a)
        if a.shape != canvas.shape:
            raise ValueError('layer size mismatch')
        aa = a[..., 3:4]
        canvas[..., :3] = a[..., :3] * aa + canvas[..., :3] * (1 - aa)
        canvas[..., 3:4] = aa + canvas[..., 3:4] * (1 - aa)
    return canvas, used


def clean_component(alpha_crop):
    """Keep ONLY the alpha connected component nearest/containing the crop centre.

    TB2 hold images have a transparent mounting hole at the placement centre, so
    the label is picked as the component touching the seed disk around the centre
    (largest such component if several); falls back to largest component overall.
    """
    a = (alpha_crop > 25).astype(np.uint8)
    lab, n = ndimage.label(a)
    yy, xx = np.mgrid[0:S, 0:S]
    seed_mask = (a > 0) & (((yy - S // 2) ** 2 + (xx - S // 2) ** 2) < SEED_R ** 2)
    seed_labels = [l for l in np.unique(lab[seed_mask]) if l != 0]
    chosen = 0
    if seed_labels:
        n_seed = len(seed_labels)
        counts = ndimage.sum(a, lab, seed_labels)
        chosen = int(seed_labels[int(np.argmax(counts))])
    else:
        n_seed = 0
        if n > 0:
            counts = ndimage.sum(a, lab, index=np.arange(1, n + 1))
            chosen = int(np.argmax(counts)) + 1
    keep = (lab == chosen) if chosen > 0 else np.zeros_like(a)
    fallback = bool(keep.sum() < MIN_KEEP and n > 0)
    if fallback:
        counts = ndimage.sum(a, lab, index=np.arange(1, n + 1))
        chosen = int(np.argmax(counts)) + 1
        keep = (lab == chosen)
    return keep, fallback, n_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', type=int, required=True)
    args = ap.parse_args()
    lay = args.layout
    OUT = ROOT / f'data/cross/tension{lay}/processed'
    plc = pd.read_csv(OUT / 'placements.csv')
    pids = plc.placement_id.to_numpy()
    assert np.all(np.diff(pids) > 0), 'placements.csv not sorted by placement_id'

    xmin, xmax = float(plc.x.min()), float(plc.x.max())
    ymin, ymax = float(plc.y.min()), float(plc.y.max())
    psid, (el, er, eb, et), layers = select_product_size(lay, xmin, xmax, ymin, ymax)
    canvas, used_sets = compose_layers(layers)
    H, W = canvas.shape[:2]
    print(f'layout {lay}: product_size={psid} edges=(-92..92,0..144)=({el},{er},{eb},{et}) '
          f'canvas={W}x{H} holes x[{xmin},{xmax}] y[{ymin},{ymax}] sets={used_sets}')
    print('layers:', {s: layers[s] for s in used_sets})

    patches = np.zeros((len(plc), S, S, 3), dtype=np.uint8)
    alphas = np.zeros((len(plc), S, S), dtype=np.uint8)
    map_xy = []
    for i, r in plc.iterrows():
        px = int(round((float(r.x) - el) / (er - el) * W))
        py = int(round((et - float(r.y)) / (et - eb) * H))
        map_xy.append((px, py))
        x0 = px - S // 2; y0 = py - S // 2
        sub = np.zeros((S, S, 4), dtype=np.float32)
        xs0, ys0 = max(0, x0), max(0, y0)
        xs1, ys1 = min(W, x0 + S), min(H, y0 + S)
        if ys1 > ys0 and xs1 > xs0:
            sub[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = canvas[ys0:ys1, xs0:xs1]
        a = sub[..., 3:4]
        rgb = sub[..., :3] * a + (GRAY / 255.0) * (1 - a)
        patches[i] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        alphas[i] = (a[..., 0] * 255).astype(np.uint8)

    centre_alpha = alphas[:, S // 2, S // 2]
    literal_hit = float((centre_alpha > 25.5).mean())
    # alignment validation robust to transparent mounting-hole cutout at the centre:
    # disk r<=10 coverage, nearest foreground distance, and shifted control
    yy, xx = np.mgrid[0:S, 0:S]
    disk = ((yy - S // 2) ** 2 + (xx - S // 2) ** 2) <= 10 ** 2
    disk_cov = np.array([float((alphas[i][disk] > 25).mean()) for i in range(len(plc))])
    fg_hit_disk = float((disk_cov > 0.3).mean())
    cov_before = float((alphas > 25).mean())
    np.savez_compressed(OUT / 'hold_patches96.npz', rgb=patches, alpha=alphas, placement_id=pids)

    clean_rgb = patches.astype(np.float32)
    n_fallback = 0
    multi_seed = 0
    removed_px = []
    kept_area = []
    for i in range(len(patches)):
        keep, fb, n_seed = clean_component(alphas[i])
        n_fallback += int(fb)
        multi_seed += int(n_seed > 1)
        keepmask = keep > 0
        removed_px.append(int(((alphas[i] > 25) & ~keepmask).sum()))
        kept_area.append(int(keepmask.sum()))
        clean_rgb[i][~keepmask] = GRAY
    clean_u8 = clean_rgb.astype(np.uint8)
    np.savez_compressed(OUT / 'hold_patches96_clean.npz', rgb=clean_u8, placement_id=pids)

    # clean patch validation: kept component touches seed disk in every patch
    kept_cov = float(np.mean(kept_area) / (S * S))
    stats = dict(
        layout=lay, product_size=int(psid), edges=[el, er, eb, et],
        canvas=[int(W), int(H)], layers={str(s): layers[s] for s in used_sets},
        n_placements=int(len(plc)),
        centre_alpha_hit_rate=literal_hit,
        centre_alpha_hit_count=int((centre_alpha > 25.5).sum()),
        disk_r10_alpha_coverage_mean=float(disk_cov.mean()),
        disk_r10_foreground_hit_rate=fg_hit_disk,
        n_centre_alpha_misses=int((centre_alpha <= 25.5).sum()),
        centre_note='TB2 hold art has a small transparent mounting hole at the placement centre; '
                    'exact-centre alpha is 0 there but the hold body surrounds the centre '
                    '(disk r10 coverage mean %.3f, foreground hit rate %.3f)' % (float(disk_cov.mean()), fg_hit_disk),
        alpha_coverage_before_clean=cov_before,
        cleanup_fallback=n_fallback,
        cleanup_multi_seed_patches=multi_seed,
        removed_px_mean=float(np.mean(removed_px)),
        removed_px_total=int(np.sum(removed_px)),
        kept_area_mean=float(np.mean(kept_area)),
        kept_area_frac=kept_cov,
    )
    (OUT / 'patch_stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    rng = np.random.default_rng(0)
    sel = rng.choice(len(plc), min(20, len(plc)), replace=False)
    sheet = Image.new('RGB', (5 * S, 4 * S), (30, 30, 30))
    for k, i in enumerate(sel):
        sheet.paste(Image.fromarray(clean_u8[i]), ((k % 5) * S, (k // 5) * S))
    shp = ROOT / f'scratch/tension{lay}_patch_sheet.png'
    sheet.save(shp)
    print('sheet saved', shp)


if __name__ == '__main__':
    main()
