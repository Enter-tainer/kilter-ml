"""Generic per-board visual hold pipeline: composite hold-set layers, crop & clean 96x96 patches, DINOv2 CLS features.

Usage: python cross_vision_pipeline.py --board decoy --layout 2 --product-size 1
Reads placements from data/cross/<board>/processed/placements.csv and catalog image rows;
writes hold_patches96_clean.npz and vision_dino.npy into processed dir plus stats JSON to scratch/.
"""
import argparse, json, sqlite3
from collections import deque
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load_canvas(board, layout, psize):
    cat = sqlite3.connect(ROOT / 'data/cross/catalog.db')
    sizes = pd.read_sql_query('select * from board_product_sizes where board_type=? and id=?', cat, params=(board, psize)).iloc[0]
    rows = pd.read_sql_query(
        'select id, set_id, image_filename from board_product_sizes_layouts_sets where board_type=? and layout_id=? and product_size_id=? order by set_id, id',
        cat, params=(board, layout, psize))
    cat.close()
    assert len(rows) > 0, (board, layout, psize)
    W, H = Image.open(ROOT / f'data/cross/{board}_images' / rows.iloc[0].image_filename).size
    canvas = np.zeros((H, W, 4), dtype=np.float32)
    layer_info = []
    for r in rows.itertuples():
        img = Image.open(ROOT / f'data/cross/{board}_images' / r.image_filename)
        img.load()
        a = np.array(img.convert('RGBA'), dtype=np.float32) / 255.0
        assert a.shape[:2] == (H, W), (board, r.image_filename, a.shape, (H, W))
        aa = a[..., 3:4]
        canvas[..., :3] = a[..., :3] * aa + canvas[..., :3] * (1 - aa)
        canvas[..., 3:4] = aa + canvas[..., 3:4] * (1 - aa)
        layer_info.append(dict(set_id=int(r.set_id), image_filename=r.image_filename,
                               opaque_frac=round(float((a[..., 3] > 0.1).mean()), 4)))
    return sizes, rows, canvas, W, H, layer_info


def clean_component(alpha_u8, S=96):
    """Keep foreground connected component containing crop centre (seed within r=14 of centre); fallback largest."""
    a = (alpha_u8 > 25).astype(np.uint8)
    yy, xx = np.mgrid[0:S, 0:S]
    seeds = np.argwhere((a > 0) & (((yy - S // 2) ** 2 + (xx - S // 2) ** 2) < 14 ** 2))
    keep = np.zeros_like(a)
    if len(seeds):
        q = deque(map(tuple, seeds))
        keep[tuple(seeds.T)] = 1
        while q:
            y, x = q.popleft()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < S and 0 <= nx < S and a[ny, nx] and not keep[ny, nx]:
                    keep[ny, nx] = 1
                    q.append((ny, nx))
    used_fallback = False
    if keep.sum() < 30:
        used_fallback = True
        seen = np.zeros_like(a); best = []
        for y0, x0 in np.argwhere(a):
            if seen[y0, x0]:
                continue
            comp = [(y0, x0)]; seen[y0, x0] = 1; qq = deque([(y0, x0)])
            while qq:
                y, x = qq.popleft()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < S and 0 <= nx < S and a[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = 1; qq.append((ny, nx)); comp.append((ny, nx))
            if len(comp) > len(best):
                best = comp
        keep[:] = 0
        if best:
            ys, xs = zip(*best); keep[np.array(ys), np.array(xs)] = 1
    return keep, bool(used_fallback), len(seeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--board', required=True)
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--product-size', type=int, required=True)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    board, layout, psize = args.board, args.layout, args.product_size
    OUT = Path(args.out) if args.out else ROOT / f'data/cross/{board}/processed'
    OUT.mkdir(parents=True, exist_ok=True)
    plc = pd.read_csv(OUT / 'placements.csv')
    # catalog set_id per placement (placements.csv stores only binary foot set feature)
    cat = sqlite3.connect(ROOT / 'data/cross/catalog.db')
    catpl = pd.read_sql_query('select id, set_id from board_placements where board_type=? and layout_id=?', cat, params=(board, layout))
    cat.close()
    plc = plc.merge(catpl.rename(columns={'id': 'placement_id', 'set_id': 'catalog_set_id'}), on='placement_id', how='left')
    assert plc.catalog_set_id.notna().all(), 'placement lookup failed'
    plc['catalog_set_id'] = plc.catalog_set_id.astype(int)

    sizes, rows, canvas, W, H, layer_info = load_canvas(board, layout, psize)
    needed_sets = sorted(plc.catalog_set_id.unique().tolist())
    avail_sets = sorted(rows.set_id.astype(int).unique().tolist())
    missing_sets = sorted(set(needed_sets) - set(avail_sets))
    assert not missing_sets, f'missing image layers for sets {missing_sets}; available {avail_sets}'
    l, r, bt, tp = float(sizes.edge_left), float(sizes.edge_right), float(sizes.edge_bottom), float(sizes.edge_top)
    assert plc.x.between(l, r).all() and plc.y.between(bt, tp).all(), 'placements outside product-size edges'

    px = np.rint((plc.x.to_numpy() - l) / (r - l) * W).astype(int)
    py = np.rint((tp - plc.y.to_numpy()) / (tp - bt) * H).astype(int)
    px = np.clip(px, 0, W - 1); py = np.clip(py, 0, H - 1)

    # alignment validation: composite alpha at centre and within radius 4
    A = canvas[..., 3]
    centre_alpha = A[py, px]
    r4_hit = []
    for x, y in zip(px, py):
        r4_hit.append(bool((A[max(0, y - 4):min(H, y + 5), max(0, x - 4):min(W, x + 5)] > 0.1).any()))
    r4_hit = np.array(r4_hit)

    S = 96
    patches = np.full((len(plc), S, S, 3), 115, dtype=np.uint8)
    alphas = np.zeros((len(plc), S, S), dtype=np.uint8)
    for i in range(len(plc)):
        cx, cy = int(px[i]), int(py[i])
        x0, y0 = cx - S // 2, cy - S // 2
        sub = np.zeros((S, S, 4), dtype=np.float32)
        xs0, ys0 = max(0, x0), max(0, y0); xs1, ys1 = min(W, x0 + S), min(H, y0 + S)
        sub[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = canvas[ys0:ys1, xs0:xs1]
        a = sub[..., 3:4]
        rgb = sub[..., :3] * a + (115.0 / 255.0) * (1 - a)
        patches[i] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        alphas[i] = (a[..., 0] * 255).astype(np.uint8)

    clean_rgb = patches.astype(np.float32)
    fallback = 0; nseed_empty = 0; kept_px = []; comp_frac = []
    for i in range(len(plc)):
        keep, fb, nseeds = clean_component(alphas[i])
        fallback += int(fb); nseed_empty += int(nseeds == 0)
        m = keep == 0
        clean_rgb[i][m] = 115
        kept_px.append(int(keep.sum()))
        comp_frac.append(float(keep.mean()))
    clean_u8 = clean_rgb.astype(np.uint8)
    np.savez_compressed(OUT / 'hold_patches96_clean.npz', rgb=clean_u8, placement_id=plc.placement_id.to_numpy())
    np.savez_compressed(OUT / 'hold_patches96.npz', rgb=patches, alpha=alphas, placement_id=plc.placement_id.to_numpy())

    # contact sheet: 20 random patches, 5 cols
    rng = np.random.default_rng(0)
    sel = rng.choice(len(plc), min(20, len(plc)), replace=False)
    sheet = Image.new('RGB', (5 * S, ((len(sel) + 4) // 5) * S), (30, 30, 30))
    for k, i in enumerate(sel):
        sheet.paste(Image.fromarray(clean_u8[i]), ((k % 5) * S, (k // 5) * S))
    sheet_path = ROOT / f'scratch/{board}_patch_sheet.png'
    sheet.save(sheet_path)

    # DINOv2-small features
    import torch
    from transformers import Dinov2Model
    model = Dinov2Model.from_pretrained('facebook/dinov2-small').eval()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    feats = []
    with torch.no_grad():
        for i in range(0, len(clean_u8), 32):
            batch = clean_u8[i:i + 32].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
            x = torch.from_numpy(batch).to(dev)
            x = torch.nn.functional.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
            x = (x - mean) / std
            o = model(pixel_values=x)
            feats.append(o.last_hidden_state[:, 0].cpu().numpy())
    feats = np.concatenate(feats).astype(np.float32)
    np.save(OUT / 'vision_dino.npy', feats)

    # image download sanity from local disk (catalog unique vs present)
    img_root = ROOT / f'data/cross/{board}_images'
    cat = sqlite3.connect(ROOT / 'data/cross/catalog.db')
    all_imgs = sorted({r[0] for r in cat.execute('select image_filename from board_product_sizes_layouts_sets where board_type=? and image_filename is not null', (board,))})
    cat.close()
    present = [f for f in all_imgs if (img_root / f).exists() and (img_root / f).stat().st_size > 100]
    missing = sorted(set(all_imgs) - set(present))

    stats = dict(
        board=board, layout=layout, product_size_id=psize, image_size=[W, H],
        product_edges=dict(left=l, right=r, bottom=bt, top=tp),
        needed_sets=needed_sets, available_sets=avail_sets, missing_sets=missing_sets,
        layers=layer_info, n_placements=int(len(plc)),
        placement_id_order='ascending placement_id (matches placements.csv/token order)',
        centre_hit_exact_alpha_gt_0_1=round(float((centre_alpha > 0.1).mean()), 4),
        centre_hit_within_r4=round(float(r4_hit.mean()), 4),
        mean_centre_alpha=round(float(centre_alpha.mean()), 4),
        clean_fallback_count=int(fallback), empty_seed_count=int(nseed_empty),
        mean_kept_fraction=round(float(np.mean(comp_frac)), 4),
        mean_kept_pixels=round(float(np.mean(kept_px)), 1),
        patches_shape=list(clean_u8.shape), feature_shape=list(feats.shape),
        feature_norm_mean=round(float(np.linalg.norm(feats, axis=1).mean()), 3),
        feature_std_mean=round(float(feats.std(0).mean()), 4),
        patch_sheet=str(sheet_path.relative_to(ROOT)),
        images=dict(catalog_unique=len(all_imgs), downloaded=len(present), missing=missing),
        downloaded_hint=dict(distinct_catalog_rows=len(rows)),
    )
    (ROOT / f'scratch/cross_vision_stats_{board}.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != 'layers'}, indent=2))


if __name__ == '__main__':
    main()
