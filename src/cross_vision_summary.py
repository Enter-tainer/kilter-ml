"""Aggregate cross-board vision pipeline results into results/cross_vision_other_summary.json."""
import json, sqlite3
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BOARDS = {
    'decoy': dict(layout=2, product_size=1, snapshot='data/cross/decoy2.db'),
    'grasshopper': dict(layout=1, product_size=4, snapshot='data/cross/grasshopper1.db'),
    'soill': dict(layout=1, product_size=2, snapshot='data/cross/soill1.db'),
    'touchstone': dict(layout=1, product_size=1, snapshot='data/cross/touchstone1.db'),
}
WHY = {
    'decoy': "Two layouts: 2 'Dungeon Trainer' (458 placements) vs 1 'Dots' (458 placements). Layout 2 has 9576 raw climbs / 8937 listed -> 8916 cleaned climbs and 3066 usable samples; layout 1 has only 121 raw -> 105 cleaned and 0 usable (verified by building it separately). Layout 2 product_size 1 ('12 x 12', edges -68..68 / 0..144) has image layers for all 19 needed sets (sets 2..20) and covers all placements; chosen layout 2.",
    'grasshopper': "Only layout 1 'Grasshopper 2020' (466 placements, 24577 raw climbs). Product_size 4 ('GrandMaster 12 x 12 with Tweeners'; edges -68..68 / 0..144) is the only size whose image rows cover all 6 sets used by placements (1..6, 6 files); product_size 1 lacks sets 4-6. Chosen layout 1 / size 4.",
    'soill': "Only layout 1 'Summer 2024' (340 placements, 2451 raw climbs). Product_size 2 ('12 x 12', edges -72..72 / -16..144, image 2-v2.png) covers all placement coords; product_size 1 ('8 x 12', edges -48..48) does not cover x up to +-64. Chosen layout 1 / size 2.",
    'touchstone': "Only layout 1 'Winter 2020' (648 placements, 1528 raw climbs). Only product_size 1 ('Full Size', edges -72..72 / -12..144, image 1-v4.png) exists; it covers all placement coords. Chosen layout 1 / size 1.",
}
manifest = {e['boardType']: e for e in json.load(open(ROOT / 'scratch/new_manifest.json'))['entries']
            if e['boardType'] in BOARDS and e['layoutId'] == {'decoy': 2, 'grasshopper': 1, 'soill': 1, 'touchstone': 1}[e['boardType']]}
cat = sqlite3.connect(ROOT / 'data/cross/catalog.db')

out = {}
for board, cfg in BOARDS.items():
    proc = ROOT / f'data/cross/{board}/processed'
    climbs = pd.read_parquet(proc / 'climbs.parquet')
    samples = pd.read_parquet(proc / 'samples.parquet')
    placements = pd.read_csv(proc / 'placements.csv')
    grades = pd.read_csv(proc / 'difficulty_grades.csv')
    tok = np.load(proc / 'tokens.npz')
    tfeats = np.load(proc / 'token_feats.npy')
    cfeats = np.load(proc / 'climb_feats.npy')
    pat = np.load(proc / 'hold_patches96_clean.npz')
    dino = np.load(proc / 'vision_dino.npy')
    vstats = json.load(open(ROOT / f'scratch/cross_vision_stats_{board}.json'))

    snap = sqlite3.connect(ROOT / cfg['snapshot'])
    raw = snap.execute('select count(*) from board_climbs where layout_id=?', (cfg['layout'],)).fetchone()[0]
    listed = snap.execute('select count(*) from board_climbs where layout_id=? and is_listed=1', (cfg['layout'],)).fetchone()[0]
    snap.close()
    usable = samples[samples.usable == 1]
    sp = usable.split.value_counts().to_dict()
    grade_ids = sorted(usable.grade_id.unique().tolist())
    vg = grades.set_index('difficulty').v_grade.to_dict()
    angle_counts = usable.angle.value_counts().sort_index().to_dict()
    # integrity checks
    pids_placements = placements.placement_id.to_numpy()
    pids_patches = pat['placement_id']
    assert len(pids_patches) == len(placements) and np.array_equal(pids_patches, pids_placements), board
    assert pat['rgb'].shape == (len(placements), 96, 96, 3)
    assert dino.shape == (len(placements), 384)
    assert tok['offsets'].shape[0] == len(climbs) + 1
    assert tfeats.shape[0] == int(tok['offsets'][-1]) and cfeats.shape[0] == len(climbs)
    assert set(climbs.split.unique()) <= {'train', 'val', 'test'}

    # images present check
    img_root = ROOT / f'data/cross/{board}_images'
    cat_imgs = sorted({r[0] for r in cat.execute('select image_filename from board_product_sizes_layouts_sets where board_type=? and image_filename is not null', (board,))})
    cat_rows = cat.execute('select count(*) from board_product_sizes_layouts_sets where board_type=?', (board,)).fetchone()[0]
    present = [f for f in cat_imgs if (img_root / f).exists() and (img_root / f).stat().st_size > 100]
    missing = sorted(set(cat_imgs) - set(present))

    out[board] = dict(
        chosen_layout=dict(layout_id=cfg['layout'], why=WHY[board], snapshot_path=cfg['snapshot'],
                           snapshot_url=manifest[board]['url'], pid_offset=0,
                           pid_offset_check='offset 0 matches all frame pids to catalog board_placements ids; offsets 1000/2000/... match 0; coordinate scale 1.0 (holes and product_size edges share inch units, no --x-scale/--y-scale needed)'),
        dataset=dict(raw_climbs=int(raw), listed_climbs=int(listed), clean_climbs=int(len(climbs)),
                     samples=int(len(samples)), usable=int(len(usable)),
                     usable_splits=dict(train=int(sp.get('train', 0)), val=int(sp.get('val', 0)), test=int(sp.get('test', 0))),
                     climbs_splits=climbs.split.value_counts().to_dict(),
                     usable_grade_id_range=[int(min(grade_ids)), int(max(grade_ids))],
                     usable_v_grade_range=[vg[min(grade_ids)], vg[max(grade_ids)]],
                     usable_grade_dist={str(k): int(v) for k, v in usable.grade_id.value_counts().sort_index().items()},
                     angles_usable={str(k): int(v) for k, v in angle_counts.items()},
                     angle_range=[float(samples.angle.min()), float(samples.angle.max())],
                     n_placements=int(len(placements)),
                     n_tokens=int(tok['offsets'][-1]),
                     n_token_arrays={k: list(tok[k].shape) for k in ('offsets', 'placement', 'role', 'set_id', 'x_in', 'y_in')},
                     token_feats_shape=list(tfeats.shape), climb_feats_shape=list(cfeats.shape),
                     files=sorted(p.name for p in proc.iterdir() if p.is_file())),
        images=dict(catalog_rows=int(cat_rows), catalog_unique_files=len(cat_imgs), downloaded=len(present), missing=missing,
                    layers_used=vstats['layers'], image_size=vstats['image_size'], product_size_id=cfg['product_size'],
                    product_edges=vstats['product_edges']),
        alignment=dict(centre_hit_exact_alpha_gt_0_1=vstats['centre_hit_exact_alpha_gt_0_1'],
                       centre_hit_within_r4=vstats['centre_hit_within_r4'],
                       mean_centre_alpha=vstats['mean_centre_alpha'],
                       clean_component_fallback_count=vstats['clean_fallback_count'],
                       empty_seed_count=vstats['empty_seed_count']),
        patches=dict(shape=list(pat['rgb'].shape), placement_id_order='ascending placement_id, matches placements.csv and token placement index',
                     mean_kept_fraction=vstats['mean_kept_fraction'], mean_kept_pixels=vstats['mean_kept_pixels'],
                     sheet=vstats['patch_sheet']),
        features=dict(path='data/cross/%s/processed/vision_dino.npy' % board, shape=list(dino.shape),
                      norm_mean=vstats['feature_norm_mean'], std_mean=vstats['feature_std_mean'],
                      all_finite=bool(np.isfinite(dino).all())),
    )
(ROOT / 'results').mkdir(exist_ok=True)
(ROOT / 'results/cross_vision_other_summary.json').write_text(json.dumps(out, indent=2))
print(json.dumps({b: dict(clean=out[b]['dataset']['clean_climbs'], samples=out[b]['dataset']['samples'],
                          usable=out[b]['dataset']['usable'], splits=out[b]['dataset']['usable_splits'],
                          grade_range=out[b]['dataset']['usable_grade_id_range'],
                          angles=list(out[b]['dataset']['angles_usable'].keys()),
                          align=out[b]['alignment'], patch=out[b]['patches']['shape'], feat=out[b]['features']['shape'])
                     for b in out}, indent=2))
