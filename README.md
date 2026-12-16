# kilter-ml

**Predicting bouldering difficulty from a climb's holds — and building a model that transfers to indoor walls it has never seen.**

<p align="center">
  <img src="docs/figures/fig_release_v1.png" alt="Release model in-domain results, 8-board leave-one-out zero-shot transfer, and new-wall calibration curve" width="100%">
</p>

<p align="center">
  <em><b>Release v1.0.</b> Left: in-domain test MAE of the released 8-board vision-only model. Middle: leave-one-board-out zero-shot MAE vs mean baseline vs adding 20 reference grades for offset calibration. Right: new-wall calibration curve — ~20 reference grades almost close the zero-shot gap to oracle board-offset correction.</em>
</p>

## Release v1.0.0

[**Download the release assets →**](https://github.com/Enter-tainer/kilter-ml/releases/tag/v1.0.0)

| asset | what it is |
|---|---|
| `kilter-ml-vision-v1.pt` | wrapped checkpoint `{'enc': state_dict, 'cfg': config, 'version': 'v1.0.0'}` (6.5 MB, 1.12 M params) |
| `config.json` | architecture flags, board ordering/offsets, feature pipeline, training config, caveats |
| `metrics.json` | final in-domain metrics, 8-board LOO matrix, calibration summary, feature diagnostics |
| `pca128_hybrid.npz` | PCA-128 transform (`mean`, `components`, `explained_variance_ratio`) for the 768-d DINOv2+DINOv3 hold features |
| `loo_all_summary.csv` | leave-one-board-out zero-shot MAE vs mean baseline |
| `unseen_calibration_summary.csv` | per-board zero-shot bias, oracle calibration, and k-label calibration curves |

Dataset/board catalogs are **not** redistributed; get them from the public Boardsesh snapshots (see [Data](#data) below). DINOv3 weights are used under the DINOv3 license (research use).

## What this is

A climbing board gives you a set of holds (placement id, role, wall position, wall angle) and a community difficulty label. Two very different things carry difficulty:

1. **Geometry**: where holds are, how they relate to each other, and the wall angle.
2. **Hold appearance**: what each hold actually looks like (big sloper vs small crimp vs jug).

The project's main finding is that **hold identity embeddings (`placement_id`) and board tokens memorize a single board and its grade scale**. Removing them and using only geometry + hold images gives a much better model for the real goal: **grading climbs on a new indoor wall**.

Design principles of the released model:

- **Vision-only**: no placement-id embeddings and no board/set conditioning. Each token carries geometry, role, a shared set embedding, and a visual embedding of the hold.
- **Physical-scale hold patches**: every hold is rendered from the board artwork on a fixed physical crop (not normalized to hold size), and the silhouette mask is used for **mask-aware DINO pooling**.
- **Strong frozen visual encoders**: DINOv2-small + DINOv3 ViT-S/16 mask-pooled features, concatenated, compressed with **PCA-128** as a regularizer.
- **Explicit scale conditioning (FiLM)**: hold size / clipping / missing-patch flags modulate every token (`x*(1+γ)+β`), without throwing away the appearance features.
- **Honest cross-board evaluation**: 8-board leave-one-board-out matrix, label-calibration diagnostics, multi-seed checks, and a written record of everything that did *not* work (`NOTES.md`).

## Headline results

Final model, trained on all 8 image-backed boards, test MAE on each board's held-out test split (grade-id scale, one id ≈ half a Font grade):

| board | placements | test rows | test MAE | exact V | ±1 V |
|---|---:|---:|---:|---:|---:|
| Kilter Board Original | 692 | 9,556 | **1.2872** | 40.5% | 84.3% |
| Tension Board 1 (layout 9) | 303 | 2,576 | **1.2576** | 43.7% | 85.3% |
| Tension Board 2 Mirror (10) | 690 | 1,703 | **1.1181** | 44.5% | 86.2% |
| Tension Board 2 Spray (11) | 690 | 1,356 | **1.1718** | 41.3% | 84.8% |
| Decoy | 458 | 291 | **1.2085** | 45.7% | 87.3% |
| Grasshopper | 466 | 686 | **1.0365** | 49.3% | 91.4% |
| So iLL | 340 | 75 | **1.1427** | 46.7% | 88.0% |
| Touchstone | 648 | 33 | **1.7880** | 33.3% | 81.8% |

**Unseen-board zero-shot** (leave-one-board-out; PCA-128 refit without the target board, scale FiLM, same training recipe; single seed):

| target board | test n | mean baseline | zero-shot MAE | zero-shot ±1V | +20 ref MAE | +20 ref ±1V |
|---|---:|---:|---:|---:|---:|---:|
| Kilter | 9,556 | 3.720 | **2.360** | 58.4% | 2.105 | 64.4% |
| Tension TB1 | 2,576 | 3.485 | **2.946** | 50.5% | 2.608 | 57.2% |
| Tension TB2 Mirror | 1,703 | 3.913 | **2.131** | 63.1% | 1.912 | 68.5% |
| Tension TB2 Spray | 1,356 | 3.854 | **1.760** | 71.2% | 1.760 | 71.2% |
| Decoy | 291 | 3.295 | **3.259** | 44.0% | 2.336 | 58.1% |
| Grasshopper | 686 | 3.100 | **1.936** | 72.3% | 1.725 | 76.0% |
| So iLL | 75 | 2.087 | **2.854** | 53.3% | 1.831 | 76.1% |
| Touchstone | 33 | 3.175 | **3.568** | 42.4% | 1.957 | 73.3% |

Average over the 5 boards with test n ≥ 300: **2.227 MAE vs 3.615 mean baseline**. So iLL/Touchstone tests are tiny (75/33 rows) and not reliable; Decoy is the one mid-size board where zero-shot is almost at the mean baseline.

`±1V` uses the same Kilter grade-id → V mapping as the in-domain table. Raw zero-shot ±1V is low because the board offset shifts every prediction; offset calibration with 20 reference grades lifts the mean across 8 boards from **56.9% to 68.1% ±1V** (oracle bias correction: 69.0%).

**What makes unseen-board numbers work: board-offset calibration.** Zero-shot predictions rank climbs well (Pearson corr 0.61–0.88, slope ~0.85–1.03) but have a large systematic board-level offset (e.g. +1.5 id on Kilter, +2.8 on Decoy, +3.6 on Touchstone), because each community's grade scale has a different mean. Across all 8 boards:

| calibration | mean test MAE |
|---|---:|
| zero-shot, no labels | 2.602 |
| 5 reference grades (constant offset) | 2.199 |
| 10 reference grades | 2.092 |
| **20 reference grades** | **2.029** |
| 100 reference grades | 1.997 |
| oracle bias correction | 1.984 |

**~10–20 reference grades on a new wall close almost the entire gap to oracle offset correction.** This is the practical route to a new indoor wall: use the vision-only model zero-shot + a tiny board-level calibration set.

Multi-seed check (same config, seeds 0/1/2): raw zero-shot MAE on Grasshopper ranged 1.82–2.43 and on Decoy 3.25–3.93 — mostly because the board offset itself varies by seed — while affine/offset-calibrated error was stable (Grasshopper 1.63–1.72, Decoy 2.21–2.29). Treat small single-seed differences as noise; use calibrated metrics and multiple seeds.

## Method

### Boards & data

8 image-backed boards are included in v1: Kilter Board Original, Tension Board 1 (layout 9), Tension Board 2 Mirror/Spray (layouts 10/11), Decoy, Grasshopper, So iLL, Touchstone. Each comes from a public Boardsesh snapshot plus board catalog/layer artwork:

- Climb labels + frames: Boardsesh snapshots (Kilter v2 2026-12-15; cross-board snapshots 2026-12-16). Frames encode `placement_id + role`.
- Geometry: board catalog — placements, hole coordinates in inches, role families (start/hand/finish/foot), sets, grade tables.
- Cleaning: listed/non-hidden climbs only, parseable frame strings, 2–60 holds, at least one start and finish, drop placeholder grades, valid grade ids, `ascensionist_count ≥ 5`, de-duplicate and split by hold-set fingerprint (`fp`) so near-identical climbs never straddle splits.
- Labels: `difficulty_average` on each board's grade-id ladder (community vote average); one id ≈ half a Font grade. Grade drift between snapshots is small: 93% of Kilter rows were unchanged over ~2.5 months in our analysis (`src/grade_drift.py`).

### Hold tokens

An unordered set of hold tokens, each with:

- 6 geometric features: `x, y` (m), distance to nearest hold / hand / foot, and `y` rank within the climb (first 5 scaled by 1/4);
- role embedding (16-d), shared set embedding (8-d, `n_sets=2`; **no board token**);
- mask flag (1-d, used by the MLM-pretrained encoder);
- visual embedding (32-d) projected from the per-hold vision vector (below);
- optional 3-d hold-scale features via FiLM, applied to every token after `tok_proj`:
  `[log(max(equiv_diameter_in, 0.2)) scaled, border_clipped_flag, empty_patch_flag]`.

### Hold patches & vision features

- Every placement gets a **96×96 clean patch** from the board's transparent set-layer artwork composited over neutral gray 115. Patches use a **fixed physical crop** (Kilter 8.5 in resized; TB1 8.53 in; TB2 12.09 in; Decoy 7.82 in; Grasshopper 12.09 in; So iLL 8.53 in; Touchstone 12.80 in), so hold size is visible as pixel extent.
- The silhouette mask is the non-gray region (clean connected component around the placement; validated with local SAM3 point-prompt masks on Tension, IoU ≈ 0.93).
- Features per hold:
  - **DINOv2-small** (112×112 input, 8×8 patch tokens) → 384-d **mask-aware pooled** patch-token mean (CLS fallback for empty masks);
  - **DINOv3 ViT-S/16** (timm `vit_small_patch16_dinov3.lvd1689m` mapped into transformers `DINOv3ViTModel`, 7×7 patch tokens) → 384-d mask-aware patch-token mean;
  - concatenate → 768-d; per-board z-normalize each dimension; **PCA-128** (fit on all 8 boards, 88.1% variance; transform in `release/pca128_hybrid.npz`); the training script applies another per-board z-normalization on the 128 dims.
- Hold-scale features for FiLM come from the silhouette (equivalent diameter, clipping at patch border, missing patch flag). We also extracted absolute-size/contour descriptors (`hold_size_feats.npy`) for diagnostics and ablations.

### Model

`src/models.py::SetEncoder`: pre-norm transformer over the hold set plus `[CLS]` and a global token; 4 layers, d = 128, 4 heads, SwiGLU FFN, attention residuals (AttnRes), embedding norm, CLS+mean pooling; SmoothL1 regression head + 24-bin grade CE head (weight 0.3). The vision-only release has **no placement-id embeddings**; set embedding is shared across boards. 1.12 M parameters.

Training: init from soft-target masked-hold MLM pretrained on Kilter (`ckpt/mlm_soft_v2.pt`, 12 epochs), then 15 epochs joint 8-board training (`batch 512`, AdamW `lr 5e-4`, `wd 0.01`, cosine schedule, weighted SmoothL1(β=1) + 0.3×CE, sample weight `sqrt(log(1+asc))`). Best checkpoint by validation MAE. All numbers in this README are from that model.

### Evaluation protocol

- **In-domain**: per-board test MAE/exact V/±1 V using the fingerprint-grouped split.
- **Leave-one-board-out**: for target board t, refit PCA-128 without t, train on the other 7 boards, evaluate zero-shot on t.
- **Calibration**: fit a constant/affine offset from k labeled target climbs (`results/unseen_calibration_summary.csv`).
- **Diagnostics**: kNN board/color/position probes; uncertainty coverage (Laplace/conformal); seed checks. All raw logs and failed experiments are kept in `NOTES.md` and `REPORT.md`.

## What didn't work (and why it matters)

Recorded here so future work does not re-try the same shortcuts (`NOTES.md` has numbers):

- **Placement-id embeddings / board tokens**: better in-domain memorization, catastrophic for unseen boards; vision-only without them beat the old pid mix in-domain too (Kilter 1.283 vs 1.303) and is the only route to unseen-board zero-shot.
- **Grayscale patches, linear color-direction projection (raw or whitened), color/brightness jitter averaging, per-board ZCA**: all hurt zero-shot. Color is not pure nuisance — kNN diagnostics show features strongly encode board style (board kNN accuracy 0.89–0.92, color ridge R² 0.5–0.65), but erasing linear color directions does not transfer to held-out boards and removing color loses useful hold-type signal.
- **DINOv3 alone**: better in-domain (Kilter 1.2694) but worse cross-board zero-shot than DINOv2; concatenating DINOv2+DINOv3 + PCA-128 kept the in-domain gains and most transfer.
- **Patch-token mean instead of CLS**, **wider visual projection (64)**, **dim64 model**, **visual feature dropout 0.3**, **board-balanced sampling**, **tight-crop shape-normalized patches**, **surface-distance geometry** for cross-board, **raw hold contour features**, **DINOv3/dim experiments without PCA**: worse or target-dependent.
- **Uncertainty**: heteroscedastic Laplace head gives reasonable 80–95% intervals but under-covers the center; split conformal on val fixes it (50/80/90/95% → 49/78/89/94%; details in `NOTES.md`). Board offset is a bigger error source than model scale.

Feature diagnostics used to guide this: board kNN confusion is severe (board classification accuracy 0.89–0.92 vs 0.16 majority), color is linearly predictable (R² 0.46–0.65), and vertical board position has R² 0.24–0.28; absolute hold size correlates negatively with difficulty (Kilter r = −0.28). DINOv2 CLS linearly predicts log hold diameter with CV R² 0.97–0.99, and the size signal survives occluding the central bolt hole.

## Using the release model

The checkpoint is wrapped:

```python
import torch
from src.models import SetEncoder

ckpt = torch.load('kilter-ml-vision-v1.pt', map_location='cpu')
cfg = ckpt['cfg']
sd = ckpt['enc']
model = SetEncoder(
    dim=128, layers=4, heads=4, dropout=0.1, ff_mult=4,
    use_ids=False, pool='cls_mean', swiglu=True, emb_norm=True, attnres=True,
    use_mask_flag=True, cfeat_dim=6, n_placements=4287, n_sets=2,
    vision_table=sd['vis_table'], vis_proj_dim=32,
    hold_table=sd['hold_table'], hold_film=True,
).eval()
model.load_state_dict(sd)
```

Board ordering/offsets, feature pipeline, and exact flags are in `config.json`. To run it on one of the 8 boards, build the same `KilterDataset` tokens from the board's processed data and pass `ids[..., 0] = board_offset + local_placement_id`, `ids[..., 2] = 0` (shared set embedding). Visual features for the 8 boards are already concatenated inside `sd['vis_table']`; hold-scale features are in `sd['hold_table']` in the same placement-offset order.

**For a brand-new wall**:

1. Build the climb frames in our token format (placement ids + roles, coordinates, angle).
2. Extract 96×96 hold patches, silhouette masks, DINOv2 + DINOv3 mask-pooled features (`src/vision_feature_variants.py` / `dino3_feats.py`), per-board z-norm, apply `release/pca128_hybrid.npz`, and compute the 3-d hold-scale features.
3. Append the new board's feature rows to `vis_table`/`hold_table` (see `src/eval_unseen_vision.py` for the exact expansion logic).
4. Predict zero-shot, then calibrate a board-level offset using 10–20 reference grades (or fine-tune with a few percent of the board's labeled climbs; vision-only fine-tuning reached MAE 1.53 at 1% of climbs and 1.23 at 25% on Grasshopper).

## Reproducing the release model

```bash
# environment: torch, numpy, pandas, pyarrow, scikit-learn, matplotlib, transformers,
#              safetensors, huggingface_hub, Pillow, scipy (see requirements.txt)
cd src
PY=python

# 1) final feature pipeline (already baked into release assets; re-run to regenerate)
python dino_mask_feats.py          # DINOv2 mask-aware pooling -> vision_dino_maskmean.npy
python dino3_feats.py              # DINOv3 ViT-S/16 -> vision_dino3_maskmean.npy
python release_features.py         # per-board z-norm + PCA-128 all boards -> vision_hybrid_pca128_all.npy
python hold_size_features.py       # hold_size_feats.npy per board
python build_release.py            # wraps checkpoint/config/metrics into release/

# 2) final 8-board training (~220 s on RTX 5060 Ti 16 GB)
python mix_train.py --dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 \
  --pretrained ../ckpt/mlm_soft_v2.pt \
  --kilter-dir ../data/processed_v2 --tension-dir ../data/cross/tension/processed \
  --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed \
  --decoy-dir ../data/cross/decoy/processed --grasshopper-dir ../data/cross/grasshopper/processed \
  --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed \
  --vision --vision-only --vision-file vision_hybrid_pca128_all.npy --hold-scalar --hold-film \
  --tag release_v1 --save-model ../ckpt/release_v1.pt
```

**Data**: Boardsesh snapshots (`https://snapshots.boardsesh.com/board-snapshots/v1-gzip/manifest.json`, gzip v1 schema; Kilter v2 built 2026-12-15, cross-board snapshots 2026-12-16) + board catalog/artwork via boardlib/Climbdex mirrors. See `src/build_dataset.py`, `src/build_board.py`, `src/build_cross.py`, `src/fetch_cross_board_images.py` for the processing pipeline; raw board data is not included in this repo. MoonBoard 2016 has a processed climb dataset (`data/cross/moonboard/processed`, 38,420 usable rows) but no image-backed hold set, so it is not part of vision v1.

## Repo map (current pipeline)

```
src/
  build_dataset.py, build_board.py, build_cross.py   # Boardsesh snapshot + catalog -> processed climbs/tokens/samples
  featurize.py                                       # token/climb geometric feature cache
  dataset.py                                         # KilterDataset / FastKilterDataset (padded + CSR token paths)
  models.py                                          # SetEncoder (vision-only, FiLM, NLL/grade heads, flags)
  mix_train.py                                       # joint multi-board training (vision-only, PCA features, hold FiLM)
  train.py, pretrain.py, curve.py                    # single-board baselines, soft-target MLM, angle curve model
  make_kilter_patches.py, make_tension_patches.py,
  make_tension_tb2_patches.py, dino_mask_feats.py,
  dino3_feats.py, dino_tight_feats.py, hold_size_features.py, vision_feature_variants.py
  release_features.py, build_release.py              # final PCA-128 / release assets
  eval_unseen_vision.py, calibrate_unseen.py         # LOO zero-shot + offset calibration
  fewshot_vis_board.py, fewshot_unseen_board.py      # new-board few-shot curves
  feature_knn_diagnostics.py, debias_color_features.py, dino_hole_probe.py, grade_drift.py
  loo_all_boards.sh, vis_*_sweep.sh                  # exact experiment commands
scripts/
  make_release_figure.py, make_calibration_figure.py, make_vision_crossboards_figure.py
docs/figures/                                        # README figures
release/                                             # generated release assets (uploaded, gitignored)
NOTES.md, REPORT.md                                  # full experiment log, failed attempts, diagnostics
```

## Limitations & next steps

- **Absolute difficulty on a new wall needs a small anchor set** (10–20 reference grades for offset calibration). Ranking is already strong; without calibration, low-mean boards get systematically over-graded.
- **Hold images are required** for unseen boards; MoonBoard has no hold artwork in the public catalog, so it needs a different visual source or a non-visual model variant.
- **Small boards** (So iLL test n=75, Touchstone n=33) make their zero-shot numbers statistically weak; Decoy remains difficult zero-shot (low corr, large offset).
- **Seed variance** on small-board LOO is still non-negligible; report calibrated metrics and multi-seed averages in future work.
- **Visual encoder is frozen** (DINOv2/DINOv3 features + PCA + small projection); trainable adapters/LoRA or grip-type supervision (from hold classification datasets) is the next architectural lever.
- **Uncertainty** should be reported with split-conformal intervals rather than raw Laplace scale.
- **DINOv3** weights are downloaded via the non-gated `timm/vit_small_patch16_dinov3.lvd1689m` mirror; check the DINOv3 license before redistribution/commercial use.

## Data & license

Code is MIT-licensed (`LICENSE`). Climb data and grades belong to the respective boards/communities and are **not redistributed**; they are obtained from public Boardsesh snapshot mirrors and board catalog/artwork (via boardlib/Climbdex mirrors) for research. Thanks to Boardsesh, BoardLib, the Kilter/Tension/Decoy/Grasshopper/So iLL/Touchstone communities, Meta AI (DINOv2/DINOv3), and Hugging Face.
