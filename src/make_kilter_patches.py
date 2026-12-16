"""Extract clean 96x96 hold patches for Kilter Board Original (layout 1) from Climbdex-served layer PNGs.

Kilter layout 1 holes span multiple product sizes (16x12 side x -20..164, 12x14 top rows y up to 176), so
each placement uses a product size whose edge rect contains its hole coordinate; sets are 1 (Bolt Ons) and
20 (Screw Ons). Outputs hold_patches96_clean.npz aligned to data/processed_v2/placements.csv order and a
contact sheet.
"""
from pathlib import Path
from collections import deque
import sqlite3
import numpy as np, pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/processed_v2'
IMG = ROOT / 'data/cross/kilter_images'
CAT = ROOT / 'data/cross/catalog.db'
S = 96
CROP_IN = 8.5


def load_layers():
    con = sqlite3.connect(CAT); c = con.cursor()
    rows = c.execute("""select ps.id, ps.edge_left, ps.edge_right, ps.edge_bottom, ps.edge_top,
                               pls.set_id, pls.image_filename
                        from board_product_sizes_layouts_sets pls
                        join board_product_sizes ps on ps.id=pls.product_size_id and ps.board_type=pls.board_type
                        where pls.board_type='kilter' and pls.layout_id=1""").fetchall()
    con.close()
    sizes = {}
    for pid, l, r, b, t, sid, fn in rows:
        p = IMG / fn
        if not p.exists():
            continue
        im = Image.open(p).convert('RGBA')
        sizes.setdefault((pid, l, r, b, t), {})[sid] = im
    return {k: v for k, v in sizes.items() if 1 in v and 20 in v}


def composite_layers(layers):
    ims = [np.array(layers[s].convert('RGBA'), dtype=np.float32) / 255.0 for s in sorted(layers)]
    H = max(a.shape[0] for a in ims); W = max(a.shape[1] for a in ims)
    # require same dimensions within a size; pad if needed
    canvas = np.zeros((H, W, 4), dtype=np.float32)
    for a in ims:
        if a.shape[0] != H or a.shape[1] != W:
            aa = np.zeros((H, W, 4), dtype=np.float32); aa[:a.shape[0], :a.shape[1]] = a; a = aa
        al = a[..., 3:4]
        canvas[..., :3] = a[..., :3] * al + canvas[..., :3] * (1 - al)
        canvas[..., 3:4] = al + canvas[..., 3:4] * (1 - al)
    return canvas


def keep_center_component(alpha_mask, cy, cx):
    """Keep alpha components touching disk r=10 px around the hold centre (handles centre mounting hole)."""
    H, W = alpha_mask.shape
    yy, xx = np.mgrid[0:H, 0:W]
    seed_mask = alpha_mask & (((yy - cy) ** 2 + (xx - cx) ** 2) <= 10 ** 2)
    seeds = np.argwhere(seed_mask)
    if len(seeds) == 0:
        # fallback: any foreground within r=24; else largest comp
        seed_mask = alpha_mask & (((yy - cy) ** 2 + (xx - cx) ** 2) <= 24 ** 2)
        seeds = np.argwhere(seed_mask)
    keep = np.zeros_like(alpha_mask)
    if len(seeds) == 0:
        # largest component
        best = []
        seen = np.zeros_like(alpha_mask)
        for y0, x0 in np.argwhere(alpha_mask):
            if seen[y0, x0]: continue
            comp = [(y0, x0)]; seen[y0, x0] = 1; q = deque([(y0, x0)])
            while q:
                y, x = q.popleft()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and alpha_mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = 1; q.append((ny, nx)); comp.append((ny, nx))
            if len(comp) > len(best): best = comp
        if best:
            ys, xs = zip(*best); keep[np.array(ys), np.array(xs)] = 1
        return keep.astype(bool), True
    q = deque(map(tuple, seeds))
    for y, x in q: keep[y, x] = 1
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and alpha_mask[ny, nx] and not keep[ny, nx]:
                keep[ny, nx] = 1; q.append((ny, nx))
    return keep.astype(bool), False


def main():
    plc = pd.read_csv(OUT / 'placements.csv')
    sizes = load_layers()
    print('sizes with both sets:', {k: sorted(v.keys()) for k, v in sizes.items()})
    canv = {}
    for k, layers in sizes.items():
        comp = composite_layers(layers)
        H, W = comp.shape[:2]
        pid, l, r, b, t = k
        rgb = (comp[..., :3] * comp[..., 3:4] + 0.45 * (1 - comp[..., 3:4])) * 255.0
        canv[k] = dict(rgb=rgb, alpha=comp[..., 3], W=W, H=H, edges=(l, r, b, t))
        print('size', k, 'img', W, H, 'px/in', round(W / (r - l), 2))

    patches = np.full((len(plc), S, S, 3), 115, dtype=np.uint8)
    masks = np.zeros((len(plc), S, S), dtype=bool)
    used_size = []; exact_hit = 0; disk_hit = 0; fails = 0; fallbacks = 0
    for i, rrow in plc.iterrows():
        x, y = float(rrow.x), float(rrow.y)
        cands = [k for k in canv if k[1] <= x <= k[2] and k[3] <= y <= k[4]]
        if not cands:
            fails += 1; used_size.append(None); continue
        # prefer size with the point most interior (max min-distance-to-edge), tie-break smaller area
        def marg(k):
            l, rr, b, t = k[1], k[2], k[3], k[4]
            return (min(x - l, rr - x) / (rr - l), min(y - b, t - y) / (t - b), 1.0 / ((rr - l) * (t - b)))
        k = max(cands, key=marg); used_size.append(k[0])
        cv = canv[k]; l, rr, b, t = cv['edges']; W, H = cv['W'], cv['H']
        px = (x - l) / (rr - l) * W; py = (t - y) / (t - b) * H
        scale = W / (rr - l)
        half = max(16, int(round(CROP_IN / 2 * scale)))
        ipx, ipy = int(round(px)), int(round(py))
        patch = np.full((2 * half, 2 * half, 3), 115, dtype=np.float32)
        alpha_p = np.zeros((2 * half, 2 * half), dtype=bool)
        x0, y0 = ipx - half, ipy - half
        xa, ya = max(0, x0), max(0, y0); xb, yb = min(W, x0 + 2 * half), min(H, y0 + 2 * half)
        if xb > xa and yb > ya:
            patch[ya - y0:yb - y0, xa - x0:xb - x0] = cv['rgb'][ya:yb, xa:xb]
            alpha_p[ya - y0:yb - y0, xa - x0:xb - x0] = cv['alpha'][ya:yb, xa:xb] > 0.1
        cy, cx = half, half
        if alpha_p[cy, cx]: exact_hit += 1
        yy, xx = np.mgrid[0:2 * half, 0:2 * half]
        disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= 10 ** 2
        if alpha_p[disk].any(): disk_hit += 1
        keep, fb = keep_center_component(alpha_p, cy, cx); fallbacks += int(fb)
        clean = np.full_like(patch, 115.0); clean[keep] = patch[keep]
        # resize crop to 96x96
        im = Image.fromarray(np.clip(clean, 0, 255).astype(np.uint8)).resize((S, S), Image.LANCZOS)
        patches[i] = np.array(im)
        km = Image.fromarray((keep * 255).astype(np.uint8)).resize((S, S), Image.LANCZOS)
        masks[i] = np.array(km) > 127

    print('n', len(plc), 'fails', fails, 'size usage', pd.Series(used_size).value_counts().to_dict())
    print('exact centre alpha hit', round(exact_hit / len(plc), 3), 'disk r10 hit', round(disk_hit / len(plc), 3),
          'fallbacks', fallbacks)
    np.savez_compressed(OUT / 'hold_patches96_clean.npz', rgb=patches, placement_id=plc.placement_id.to_numpy())
    rng = np.random.default_rng(0); sel = rng.choice(len(plc), 20, replace=False)
    sheet = Image.new('RGB', (5 * S, 4 * S), (30, 30, 30))
    for j, i in enumerate(sel):
        sheet.paste(Image.fromarray(patches[i]), ((j % 5) * S, (j // 5) * S))
    sheet.save(ROOT / 'scratch/kilter_patch_sheet.png')
    print('saved scratch/kilter_patch_sheet.png')


if __name__ == '__main__':
    main()
