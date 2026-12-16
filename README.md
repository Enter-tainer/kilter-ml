# kilter-ml

**Vision-only difficulty prediction for indoor bouldering — and what it actually takes to generalize to a wall the model has never seen.**

<p align="center">
  <img src="docs/figures/fig_teaser.png" alt="Figure 1: input climb with hold photos, vision-only token model without hold or board IDs, and leave-one-board-out transfer results" width="100%">
</p>

<p align="center">
  <sub><b>Figure 1. Vision-only bouldering difficulty prediction.</b>
  <b>(A)</b> A climb is an unordered set of holds; each hold has a board position, a role (start / hand / finish / foot), and a photograph of the physical hold. The wall angle is also known. This schematic uses a real Kilter Board climb (<i>Lack of Faith</i>, 11 holds, 40°) and its actual hold patches.
  <b>(B)</b> Each hold becomes a token containing geometry, role, a shared set embedding, and a frozen DINOv2 + DINOv3 embedding of its hold photo (mask-pooled, compressed with PCA-128, projected to 32-d); hold scale enters through FiLM. Crucially, there is <b>no placement-ID embedding and no board token</b>. A 4-layer, 1.12 M-parameter set transformer predicts the grade.
  <b>(C)</b> When one board is held out entirely from training, the model transfers to that unseen wall: on the five leave-one-board-out targets with at least 300 test climbs, test MAE falls from 3.62 (mean predictor) to 2.23 zero-shot, and to 2.02 after estimating one board-level offset from 20 reference grades. For reference, the same recipe reaches 1.29 MAE on Kilter's test set when Kilter is in training. Lower is better.</sub>
</p>

<p align="center">
  <a href="https://github.com/Enter-tainer/kilter-ml/releases/tag/v1.0.0"><b>Release v1.0.0</b></a> · <a href="#5-reproducibility">Reproduce</a> · <a href="https://github.com/Enter-tainer/kilter-ml">GitHub</a>
</p>

## Abstract

Difficulty prediction for indoor bouldering is usually trained and evaluated on one board, where placement IDs and board-specific tokens can memorize the hold catalog and grade scale. We instead ask what transfers to a new indoor wall. We build a vision-only model: a climb is an unordered set of hold tokens carrying geometry, role, a shared set embedding, and a visual embedding of the physical hold from frozen DINOv2 and DINOv3 encoders. We train one 1.12 M-parameter model jointly on eight indoor boards (164,027 cleaned climbs, 4,287 placements) and evaluate it with an eight-board leave-one-board-out protocol. On the released model, in-domain test MAE is **1.287** on Kilter (84.3% within ±1 V-grade) and **1.251** averaged over all eight boards. On unseen boards, zero-shot MAE averages **2.23** versus **3.62** for a mean predictor over the five largest leave-one-board-out targets. The dominant remaining error is a per-board difficulty-scale offset rather than poor ranking; calibrating one board offset with **10–20 reference grades** reduces mean test MAE across all eight leave-one-board-out targets from **2.60 to 2.03** (oracle bias correction: 1.98). A frozen visual representation of holds plus explicit geometric tokens already transfers across walls; a small calibration set is the practical missing ingredient for new walls. Model weights, PCA transform, metrics, and calibration tables are released as **v1.0.0**.

## 1. Introduction

Indoor climbing boards record a climb as a small unordered set of holds on a fixed board layout. The same board has hundreds of placements, a few wall angles, and a large history of community-graded climbs. Existing difficulty models for these boards are typically board-specific: each placement gets an embedding, each board or layout gets a token, and the model learns that board's grade distribution. Such models can be accurate in-domain, but they conflate two things:

1. **Climbing difficulty**: hold geometry, hold type, reach, roles, angle, and movement;
2. **Board identity and community scale**: which placement IDs exist on this board, how this board's hold set is designed, and where its community's grades sit on the ladder.

The second component is fatal for our actual goal: a model that memorizes placement IDs cannot grade a climb on a gym wall whose hold catalog it has never seen. We want a model that transfers to **any indoor wall** from hold sequences and hold photographs.

We ask three practical questions:

- Which inputs are necessary for cross-wall transfer? In particular, is frozen visual hold appearance enough once hold identities and board tokens are removed?
- How well does a model trained on several boards transfer to a board excluded from training, and what is the remaining error made of?
- What is the cheapest way to deploy such a model on a new wall?

Our answer is a vision-only set transformer, evaluated leave-one-board-out, together with a calibration analysis. The result is optimistic in one sense and sobering in another: the visual + geometric representation already ranks unseen-board climbs usefully, but raw absolute grades are shifted by a board-level offset; **10–20 reference grades anchor the scale and recover most of the transferable signal** (Figure 1C).

**Contributions.**

- **Vision-only difficulty model.** A 1.12 M-parameter set transformer over hold tokens with geometry, roles, shared set embeddings, and frozen DINOv2 + DINOv3 mask-pooled hold features. No placement-ID embeddings and no board tokens.
- **Cross-board protocol and benchmark.** Eight image-backed indoor boards (Kilter, Tension TB1/TB2 Mirror/TB2 Spray, Decoy, Grasshopper, So iLL, Touchstone), 164,027 cleaned climbs with fingerprint-grouped splits, in-domain evaluation, and leave-one-board-out zero-shot evaluation with ±1 V-grade reporting.
- **New-wall calibration result.** A systematic calibration curve over eight leave-one-board-out targets showing that 10–20 labeled climbs reduce mean MAE from 2.60 to 2.03, near the 1.98 oracle board-offset correction.
- **Open release and negative results.** Release v1.0.0 with model, PCA transform, metrics and calibration tables, plus a record of representation and training variants that did not help (`NOTES.md`).

## 2. Approach

### 2.1 Problem formulation

A climb on board $b$ is a set of holds $H = \{h_i\}_{i=1}^{m}$, where each hold has a placement position on the wall, a role (start, hand, finish, foot, or unlabeled), and a photograph of the physical hold from the board artwork. The wall angle $\alpha$ is known. The target is the community difficulty average mapped to a discrete difficulty ID $y \in \{10,\ldots,33\}$ on Kilter's 24-step ladder (adjacent IDs split a Font-style grade into half steps; V-grade bins span one to three IDs). We report MAE in grade-ID units and also map predictions to V grades through the standard board grade table for exact-V and ±1-V accuracy.

For the cross-board problem, the input hold catalog and grade scale belong to board $b$. A board-specific model may use placement IDs from $b$; a transferable model may not.

### 2.2 Data and splits

We use public Boardsesh snapshots of eight indoor boards and their public board catalogs/layer artwork:

- **Kilter Board Original** (layout 1): 692 placements, 94,987 usable climbs;
- **Tension Board 1** (layout 9): 303 placements, 26,691 usable climbs;
- **Tension Board 2 Mirror** (layout 10) and **Tension Board 2 Spray** (layout 11): 690 placements each, 17,602 and 13,837 usable climbs;
- **Decoy** (458 placements, 3,066 usable), **Grasshopper** (466 placements, 7,055 usable), **So iLL** (340 placements, 445 usable), and **Touchstone** (648 placements, 344 usable).

A climb is cleaned by keeping listed, non-draft/non-hidden climbs with parseable hold frames, 2–60 holds, at least one start and one finish, a valid grade ID, and at least 5 ascents; near-duplicates and identical hold sets are grouped by a hold-set fingerprint so that all near-duplicates stay in one split (80/10/10 train/val/test by group). Across the eight boards this gives **164,027 usable climbs** (131,621 train, 16,130 validation, 16,276 test). Test sets of So iLL (75 rows) and Touchstone (33 rows) are small and are reported for completeness, not as reliable board-level estimates. Community grades drift slowly across snapshots (93.3% of Kilter rows were unchanged over ~2.5 months in our check); we keep a single snapshot per split.

### 2.3 Hold representation

For every placement we render a **96×96 clean hold patch** from the board's transparent set-layer artwork composited over neutral gray, using a fixed physical crop per board (not normalized to hold size), so hold size is visible in pixel extent. A silhouette mask separates the hold from the neutral background; on Tension, mask validation against point-prompted SAM3 masks gave IoU ≈ 0.93.

Each hold is encoded by two frozen vision backbones:

- **DINOv2-small** (8×8 patch tokens): mean of patch tokens weighted by the silhouette mask (384-d; CLS fallback for empty masks);
- **DINOv3 ViT-S/16** (7×7 patch tokens, `vit_small_patch16_dinov3.lvd1689m`): mask-weighted patch-token mean (384-d).

The two 384-d descriptors are concatenated to 768-d, per-board z-normalized, and compressed to **128 dimensions with PCA** fit on all eight boards (88.1% variance). At training time, the 128-d features are per-board standardized once more. The PCA transform is part of the release (`pca128_hybrid.npz`). An additional 3-d hold-scale descriptor — log equivalent diameter of the silhouette, border-clipping flag, and missing-patch flag — enters through a zero-initialized FiLM MLP instead of concatenation, so it modulates the token representation rather than diluting appearance.

### 2.4 Model and training

Each climb is an unordered sequence of hold tokens. A token contains:

- six geometric features: board $x,y$ in meters, distances to the nearest hold, nearest hand hold, and nearest foot hold, and normalized vertical rank within the climb;
- a 16-d role embedding;
- an 8-d **shared** set embedding (`n_sets=2` in vision-only mode; no board-specific token);
- a 1-d padding/mask flag;
- a 32-d projection of the 128-d hold visual embedding.

There is no placement-ID embedding. A `[CLS]` token and a global feature token (angle, climb-level geometric features, angle scale) enter the same 4-layer, $d=128$, 4-head transformer with SwiGLU feed-forward blocks and attention residuals. The regression head predicts difficulty with a weighted SmoothL1 loss, and an auxiliary 24-bin grade CE head contributes weight 0.3. The model has **1.12 M parameters**.

We initialize the encoder from a soft-target masked-hold MLM pretraining run on Kilter climbs (`ckpt/mlm_soft_v2.pt`, 12 epochs), then train jointly on all eight boards for 15 epochs with batch 512, AdamW (`lr 5e-4`, weight decay 0.01), and sample weights `sqrt(log(1 + ascents))`. Checkpoints are selected by validation MAE. The released v1.0.0 model uses seed 0 and the settings in `release/config.json`.

### 2.5 Evaluation and calibration

- **In-domain test**: per-board test MAE, exact-V, and ±1-V using fingerprint-grouped test splits.
- **Leave-one-board-out (LOO)**: for a target board $b$, refit PCA-128 without $b$, train on the other seven boards, and evaluate zero-shot on $b$.
- **Board-offset calibration**: at test time on an unseen board, estimate a single additive offset from $k$ labeled climbs and subtract it from all predictions. We also report an oracle affine fit and oracle bias correction as diagnostics.
- **Seed checks**: unless stated otherwise, LOO numbers are single-seed (seed 0); multi-seed checks are reported in Section 3.4.

## 3. Results

### 3.1 In-domain performance

**Table 1. Release v1.0.0 test performance** (trained on all eight boards; test rows are fingerprint-grouped; exact-V/±1-V use the board grade table).

| Board | Placements | Test rows | Test MAE ↓ | Exact V ↑ | ±1 V ↑ |
|---|---:|---:|---:|---:|---:|
| Kilter Board Original | 692 | 9,556 | **1.287** | 40.5% | 84.3% |
| Tension TB1 (layout 9) | 303 | 2,576 | **1.258** | 43.7% | 85.3% |
| Tension TB2 Mirror (10) | 690 | 1,703 | **1.118** | 44.5% | 86.2% |
| Tension TB2 Spray (11) | 690 | 1,356 | **1.172** | 41.3% | 84.8% |
| Decoy | 458 | 291 | **1.209** | 45.7% | 87.3% |
| Grasshopper | 466 | 686 | **1.037** | 49.3% | 91.4% |
| So iLL | 340 | 75 | 1.143 | 46.7% | 88.0% |
| Touchstone | 648 | 33 | 1.788 | 33.3% | 81.8% |

The unweighted eight-board mean is **1.251 MAE**. A single vision-only model with no placement IDs matches or beats the earlier board-specific single-board baseline (Kilter 1.287 vs 1.308 on the refreshed snapshot), while removing the mechanism that blocks transfer to new boards.

<p align="center">
  <img src="docs/figures/fig_release_v1.png" alt="Figure 2: in-domain results, leave-one-board-out zero-shot results, and new-wall calibration curve" width="100%">
</p>

<p align="center">
  <sub><b>Figure 2. Detailed results.</b>
  <b>Left:</b> test MAE of the released 8-board model on each board's held-out test split (Table 1). Small-board tests (So iLL n=75, Touchstone n=33) are noisy.
  <b>Middle:</b> for each target board, leave-one-board-out zero-shot MAE (orange), the mean-predictor baseline (gray), and test MAE after estimating a single offset from 20 reference grades on the target board (green). Only one scalar is added; no model weights change.
  <b>Right:</b> mean test MAE across all eight leave-one-board-out targets as a function of the number of labeled reference climbs used to estimate that board's offset. Zero labels: 2.60; 20 labels: 2.03; oracle bias correction: 1.98.</sub>
</p>

### 3.2 Zero-shot transfer to unseen boards

**Table 2. Leave-one-board-out zero-shot and calibrated transfer.** For each target board, the model and PCA-128 are trained without that board. Reported are test MAE, raw zero-shot ±1-V accuracy, MAE after estimating one additive offset from 20 reference climbs on the target board, and calibrated ±1-V. The mean-predictor baseline is shown for context.

| Target board | Test n | Mean baseline | Zero-shot MAE | Zero-shot ±1V | +20 ref. grades MAE | +20 ref. grades ±1V |
|---|---:|---:|---:|---:|---:|---:|
| Kilter | 9,556 | 3.720 | **2.360** | 58.4% | 2.105 | 64.4% |
| Tension TB1 | 2,576 | 3.485 | **2.946** | 50.5% | 2.608 | 57.2% |
| Tension TB2 Mirror | 1,703 | 3.913 | **2.131** | 63.1% | 1.912 | 68.5% |
| Tension TB2 Spray | 1,356 | 3.854 | **1.760** | 71.2% | 1.760 | 71.2% |
| Decoy | 291 | 3.295 | **3.259** | 44.0% | 2.336 | 58.1% |
| Grasshopper | 686 | 3.100 | **1.936** | 72.3% | 1.725 | 76.0% |
| So iLL | 75 | 2.087 | 2.854 | 53.3% | 1.831 | 76.1% |
| Touchstone | 33 | 3.175 | 3.568 | 42.4% | 1.957 | 73.3% |

Averaged over the **five targets with test n ≥ 300** (Kilter, Tension TB1/TB2 Mirror/TB2 Spray, Grasshopper), zero-shot MAE is **2.23** versus **3.62** for the mean predictor, and **2.02** after 20-grade board-offset calibration. Across all eight targets (including the two tiny boards), the mean is 2.60 zero-shot and 2.03 after 20 reference grades; oracle bias correction is 1.98. Raw zero-shot ±1-V is modest (56.9% across 8 boards) because board-scale shifts move every prediction; it rises to **68.1%** after 20-reference-grade calibration (oracle bias correction: 69.0%).

Why the mismatch is mostly an offset: zero-shot predictions on unseen boards correlate strongly with true grades (Pearson 0.61–0.88 across targets; slope 0.85–1.03 for the mid/large boards) but have a board-dependent bias (e.g. +1.2 on Grasshopper, +2.8 on Decoy, +3.6 on Touchstone). A single scalar removes most of the error. Two directions remain harder than the rest after calibration: Tension TB1 and Decoy, indicating some genuine feature/geometry mismatch beyond scale.

### 3.3 Calibration curve for a new wall

**Table 3. Label cost of calibrating a new wall** (mean test MAE over the eight leave-one-board-out targets; additive offset estimated from $k$ random labeled climbs on the target board, averaged over 30 draws).

| Reference grades $k$ | 0 | 5 | 10 | **20** | 50 | 100 | oracle bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean test MAE | 2.602 | 2.199 | 2.092 | **2.029** | 2.004 | 1.997 | 1.984 |

A small number of labels is enough: 10 reference grades already reach 2.09 MAE, and 20 reach 2.03, within 0.05 of oracle bias correction. This is the recommended deployment recipe for a new indoor wall: use the vision-only model zero-shot for ranking, then collect ~20 graded climbs on the wall to fit one offset. No retraining is required.

### 3.4 Multi-seed checks and negative results

Single-seed LOO gains should be read with care: raw zero-shot MAE on small targets varies across seeds (Grasshopper seeds 0/1/2: 1.82, 1.98, 2.43; Decoy: 3.25, 3.62, 3.93), while affine/offset-calibrated MAE is much more stable (Grasshopper 1.63–1.72, Decoy 2.21–2.29). The released model's in-domain variance is small. We therefore report calibrated metrics and repeated seeds where it matters.

**What did not help** (documented with numbers in `NOTES.md`):

- Placement-ID embeddings and board tokens: good in-domain memorization, poor unseen-board transfer; removing them improved both.
- Grayscale hold patches, linear color-direction projection (raw or whitened), color/brightness jitter averaging, ZCA, and dropping visual features: none improved calibrated LOO transfer. Color is strongly board-correlated in feature space, but erasing linear color directions did not transfer and removing color lost useful hold signal.
- DINOv3 alone (stronger in-domain, weaker cross-board), raw hold-size descriptors, surface-distance geometry for cross-board use, tight shape-normalized crops, unmasked patch-token mean pooling, wider visual projection, visual feature dropout, board-balanced sampling, and board-centered labels: none improved calibrated unseen-board MAE overall.
- Separate uncertainty calibration (heteroscedastic Laplace + split conformal) improves interval coverage but does not change the board-offset error, which is larger; details are in `NOTES.md`.

## 4. Release v1.0.0

[**GitHub Release v1.0.0 →**](https://github.com/Enter-tainer/kilter-ml/releases/tag/v1.0.0)

| Asset | Description |
|---|---|
| `kilter-ml-vision-v1.pt` | wrapped checkpoint `{'enc': state_dict, 'cfg': config, 'version': 'v1.0.0'}` (6.5 MB, 1.12 M parameters) |
| `config.json` | architecture flags, board order/offsets, feature pipeline, training config, caveats |
| `metrics.json` | in-domain metrics, LOO matrix, calibration summary, feature diagnostics |
| `pca128_hybrid.npz` | PCA-128 transform (`mean`, `components`, `explained_variance_ratio`) |
| `loo_all_summary.csv` | LOO zero-shot vs mean-baseline table |
| `unseen_calibration_summary.csv` | per-board zero-shot, oracle, and $k$-label calibration curves with ±1-V |

### Loading the checkpoint

```python
import torch
from src.models import SetEncoder

ckpt = torch.load("kilter-ml-vision-v1.pt", map_location="cpu")
sd, cfg = ckpt["enc"], ckpt["cfg"]
model = SetEncoder(
    dim=128, layers=4, heads=4, dropout=0.1, ff_mult=4,
    use_ids=False, pool="cls_mean", swiglu=True, emb_norm=True, attnres=True,
    use_mask_flag=True, cfeat_dim=6, n_placements=4287, n_sets=2,
    vision_table=sd["vis_table"], vis_proj_dim=32,
    hold_table=sd["hold_table"], hold_film=True,
).eval()
model.load_state_dict(sd)
```

Board order, placement offsets, and exact feature construction are in `config.json`. For one of the eight boards, build a `KilterDataset`-format climb, offset placement IDs by the board offset, set the set index to 0 (shared set embedding), and use the corresponding rows of `sd["vis_table"]` and `sd["hold_table"]`.

### Using the model on a new wall

1. Encode climb frames in the same token format (placement IDs, roles, coordinates, angle).
2. Render 96×96 clean hold patches and silhouette masks; extract DINOv2 and DINOv3 mask-pooled features; per-board z-normalize; apply `pca128_hybrid.npz`; compute the 3-d hold-scale descriptors.
3. Extend `vis_table` / `hold_table` for the new board (see `src/eval_unseen_vision.py`).
4. Predict zero-shot, then estimate one board offset from ~10–20 reference grades (or fine-tune on a few percent of the new board's climbs).

## 5. Reproducibility

Data preparation from Boardsesh snapshots and board catalogs is implemented in `src/build_dataset.py`, `src/build_board.py`, and `src/build_cross.py`. The release features and model can be reproduced from the processed board data with:

```bash
cd src
PY=python  # environment: see requirements.txt (torch, transformers, safetensors, scikit-learn, ...)

python dino_mask_feats.py       # DINOv2 mask-pooled features (384-d per model)
python dino3_feats.py           # DINOv3 ViT-S/16 mask-pooled features
python release_features.py      # board z-norm + PCA-128 -> vision_hybrid_pca128_all.npy
python hold_size_features.py    # hold_size_feats.npy per board

python mix_train.py --dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 \
  --pretrained ../ckpt/mlm_soft_v2.pt \
  --kilter-dir ../data/processed_v2 --tension-dir ../data/cross/tension/processed \
  --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed \
  --decoy-dir ../data/cross/decoy/processed --grasshopper-dir ../data/cross/grasshopper/processed \
  --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed \
  --vision --vision-only --vision-file vision_hybrid_pca128_all.npy --hold-scalar --hold-film \
  --tag release_v1 --save-model ../ckpt/release_v1.pt
python build_release.py         # wraps checkpoint/config/metrics into release/
```

The LOO, calibration, and sweep scripts are in `src/loo_all_boards.sh`, `src/calibrate_unseen.py`, and `src/vis_*_sweep.sh`; raw logs, exact commands, and all negative results are in `NOTES.md` and `REPORT.md`. The README figures are generated by `scripts/make_teaser_figure.py` and `scripts/make_release_figure.py`.

## 6. Limitations

- **New-wall deployment needs a small anchor set.** Zero-shot ranking is useful, but absolute grades require a board-level offset estimated from ~10–20 reference grades; without it, low-mean boards (e.g. Touchstone, Decoy) are systematically over-graded.
- **Hold photos are required.** MoonBoard 2016 has a usable climb split (38,420 climbs) but no public image-backed hold set in our pipeline, so it is not part of vision v1.
- **Small target boards are statistically weak.** So iLL (test n=75) and Touchstone (n=33) have unreliable zero-shot estimates; Decoy (n=291) is the hardest mid-sized target. Multi-seed calibrated metrics should accompany future claims.
- **Frozen visual encoders.** We use frozen DINOv2/DINOv3 features with PCA and a small projection; trainable adapters/LoRA, grip-type supervision, or cross-view consistency are the most promising next levers.
- **Uncertainty.** Board offset dominates interval error; split-conformal intervals should be used if uncertainty is reported.
- **Licensing.** Climb data and grades belong to their communities and are not redistributed; DINOv3 weights are accessed via the non-gated `timm/vit_small_patch16_dinov3.lvd1689m` mirror under the DINOv3 license (check before commercial use).

## 7. Data, license, and acknowledgements

Code is MIT-licensed (`LICENSE`). Climb data, board catalogs, and images are **not redistributed**; they are obtained from public Boardsesh snapshot mirrors and board catalog/artwork (via boardlib/Climbdex mirrors) for research. Thanks to Boardsesh, BoardLib, the Kilter, Tension, Decoy, Grasshopper, So iLL, and Touchstone communities, Meta AI (DINOv2/DINOv3), and Hugging Face.
