"""Build release assets (wrapped checkpoint, config, metrics) for the final vision-only model."""
import json, re, shutil
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / 'release'
REL.mkdir(exist_ok=True)

BOARDS = [
    ('kilter', 'Kilter Board Original', 'data/processed_v2', 692),
    ('tension9', 'Tension Board 1 (layout 9)', 'data/cross/tension/processed', 303),
    ('tension10', 'Tension Board 2 Mirror (layout 10)', 'data/cross/tension10/processed', 690),
    ('tension11', 'Tension Board 2 Spray (layout 11)', 'data/cross/tension11/processed', 690),
    ('decoy', 'Decoy Board', 'data/cross/decoy/processed', 458),
    ('grasshopper', 'Grasshopper Board', 'data/cross/grasshopper/processed', 466),
    ('soill', 'So iLL Board', 'data/cross/soill/processed', 340),
    ('touchstone', 'Touchstone Board', 'data/cross/touchstone/processed', 648),
]

def parse_final_log():
    txt = (ROOT / 'results/release_v1.log').read_text()
    line = [l for l in txt.splitlines() if 'BEST ep' in l][-1]
    ep = int(re.search(r'BEST ep(\d+)', line).group(1))
    mapname = {'KILTER': 'kilter', 'TENSION': 'tension9', 'TENSION10': 'tension10',
               'TENSION11': 'tension11', 'DECOY': 'decoy', 'GRASSHOPPER': 'grasshopper',
               'SOILL': 'soill', 'TOUCHSTONE': 'touchstone'}
    metrics = {}
    for m in re.finditer(r'([A-Z0-9]+) TEST mae ([\d.]+) exactV ([\d.]+) ±1V ([\d.]+)', line):
        metrics[mapname[m.group(1)]] = dict(test_mae=float(m.group(2)), exact_v=float(m.group(3)),
                                           within1_v=float(m.group(4)))
    params = float(re.search(r'params ([\d.]+)M', line).group(1))
    return ep, params, metrics

def main():
    ep, params, final_metrics = parse_final_log()
    sd = torch.load(ROOT / 'ckpt/release_v1.pt', map_location='cpu')
    if isinstance(sd, dict) and 'enc' in sd:
        sd = sd['enc']
    # boards with offsets, counts, metrics
    boff = 0; boards = []
    for name, display, d, npl in BOARDS:
        s = pd.read_parquet(ROOT / d / 'samples.parquet')
        u = s[(s.label_valid == 1) & (s.ascensionist_count >= 5)]
        counts = {sp: int((u.split == sp).sum()) for sp in ['train', 'val', 'test']}
        boards.append(dict(name=name, display=display, data_dir=d, n_placements=npl, pid_offset=boff,
                           usable_rows=counts, test_metrics=final_metrics.get(name)))
        boff += npl
    assert boff == 4287
    config = {
        'name': 'kilter-ml vision-only multi-board v1',
        'version': 'v1.0.0',
        'date': '2026-12-16',
        'model': {
            'class': 'SetEncoder (src/models.py)', 'dim': 128, 'layers': 4, 'heads': 4, 'ff_mult': 4,
            'dropout': 0.1, 'pool': 'cls_mean', 'swiglu': True, 'attnres': True, 'emb_norm': True,
            'use_ids': False, 'use_mask_flag': True, 'cfeat_dim': 6, 'vis_proj_dim': 32,
            'hold_film': True, 'n_sets': 2, 'n_placements': 4287, 'params_m': params,
            'checkpoint_format': "{'enc': state_dict, 'cfg': config, 'version': 'v1.0.0'}",
        },
        'boards': boards,
        'feature_pipeline': {
            'hold_patch': '96x96 clean patch composited over neutral gray 115; fixed physical crop per board '
                          '(Kilter 8.5in resized; TB1 8.53in; TB2 12.09in; decoy 7.82in; grasshopper 12.09in; '
                          'soill 8.53in; touchstone 12.80in); silhouette mask = RGB differs from gray 115 by >12.',
            'vision_features': 'concat( DINOv2-small CLS-style 8x8 patch-token mean pooled with silhouette mask '
                               '(384-d), DINOv3 ViT-S/16 7x7 patch-token mask-pooled (384-d) ) = 768-d; '
                               'per-board z-normalize each of 768 dims; PCA-128 (fit on all 8 boards, '
                               '88.1% variance; release/pca128_hybrid.npz); mix_train applies another per-board '
                               'z-normalization on the 128 dims.',
            'dino_models': ['facebook/dinov2-small', 'timm/vit_small_patch16_dinov3.lvd1689m (mapped to '
                            'transformers DINOv3ViTModel)'],
            'hold_scale_features': '3-d FiLM conditioning from hold silhouette: [log(max(eq_diam_in,0.2)) '
                                   'scaled (log-1.5)/0.5, border_frac, empty_flag]; FiLM MLP 3->32->2*dim '
                                   'zero-initialized, x*(1+gamma)+beta applied to every token after tok_proj.',
            'token_features': '6 geometric features [x_m, y_m, d_nearest_hold, d_nearest_hand, d_nearest_foot, '
                              'y_rank_norm] (first 5 /4), role embedding 16, shared set embedding 8 '
                              '(n_sets=2, no board token), mask flag 1, visual projection 128->32; no '
                              'placement-id embeddings.',
        },
        'training': {
            'init': 'ckpt/mlm_soft_v2.pt (soft-target masked-hold MLM pretrained on Kilter v2 climbs, 12 ep)',
            'epochs': 15, 'batch': 512, 'optimizer': 'AdamW', 'lr': 5e-4, 'weight_decay': 0.01,
            'seed': 0, 'ce_weight': 0.3, 'sample_weighting': 'sqrtlog(ascensionist_count)',
            'loss': 'weighted SmoothL1(beta=1) + 0.3 * 24-bin grade CE', 'best_epoch': ep,
            'data_snapshot': 'Boardsesh 2026-12-15/16 snapshots',
        },
        'notes': [
            'Vision-only: no placement-id embeddings, no board/set conditioning (shared set embedding only).',
            'Hold images of the target board are required for zero-shot use; unseen boards work best with '
            '10-20 reference grades for a per-board offset calibration (mean 2.60 -> 2.03 MAE across 8 LOO).',
            'Seed variance on small-board LOO zero-shot is notable (~0.2-0.5 MAE) while calibrated/ranking '
            'metrics are stable; treat single-seed raw LOO numbers cautiously.',
            'Dataset / board catalogs are NOT redistributed; see repo data section.',
            'DINOv3 weights via timm are under DINOv3 license (research use).',
        ],
    }
    # wrapped checkpoint
    torch.save({'enc': sd, 'cfg': config, 'version': 'v1.0.0'}, REL / 'kilter-ml-vision-v1.pt')
    (REL / 'config.json').write_text(json.dumps(config, indent=1, ensure_ascii=False))
    # metrics bundle
    metrics = {'final_model_test': final_metrics, 'final_model_best_epoch': ep}
    for nm, fn in [('loo_all', 'loo_all_summary.csv'), ('calibration', 'unseen_calibration_summary.csv')]:
        p = ROOT / 'results' / fn
        if p.exists():
            shutil.copy(p, REL / fn)
            df = pd.read_csv(p)
            metrics[nm] = df.to_dict(orient='records')
            if nm == 'calibration':
                cols = ['zero_shot', 'oracle_bias_corrected', 'oracle_affine', 'off_k5', 'off_k10',
                        'off_k20', 'off_k50', 'off_k100', 'aff_k20']
                metrics['calibration_means'] = {c: round(float(df[c].mean()), 4) for c in cols if c in df}
    if (ROOT / 'results/feature_knn_diagnostics.json').exists():
        metrics['feature_knn_diagnostics'] = json.loads((ROOT / 'results/feature_knn_diagnostics.json').read_text())
    (REL / 'metrics.json').write_text(json.dumps(metrics, indent=1))
    print('built release assets:', [p.name for p in sorted(REL.iterdir())])
    print('final metrics:', json.dumps(final_metrics, indent=1))

if __name__ == '__main__':
    main()
