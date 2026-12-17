<h1 align="center">kilter-ml</h1>

<p align="center"><b>A bouldering grade predictor that works on walls it has never seen.</b></p>

<p align="center">
  <a href="https://github.com/Enter-tainer/kilter-ml/releases/tag/v1.0.0"><img alt="Release v1.0.0" src="https://img.shields.io/badge/release-v1.0.0-2ea44f"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
  <img alt="Parameters: 1.12M" src="https://img.shields.io/badge/params-1.12M-8b5cf6">
  <img alt="Boards: 8" src="https://img.shields.io/badge/boards-8-ff9f1c">
  <img alt="Climbs: 164k" src="https://img.shields.io/badge/climbs-164k-informational">
</p>

**Vision-only indoor bouldering difficulty prediction.** A 1.12 M-parameter set transformer reads a climb as an unordered set of holds — wall position, role, and a *photo* of each physical hold — and predicts its grade. **No placement-ID embeddings. No board tokens.** One model trained on 8 indoor boards (164,027 climbs), evaluated on walls it has never seen.

<p align="center">
  <a href="https://github.com/Enter-tainer/kilter-ml/releases/tag/v1.0.0"><b>⬇ Download v1.0.0</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#results-at-a-glance"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="PAPER.md"><b>Technical report</b></a> &nbsp;·&nbsp;
  <a href="NOTES.md"><b>Experiment log</b></a>
</p>

<p align="center">
  <img src="docs/figures/fig_teaser.png" alt="Figure 1: (A) a real Kilter climb shown as hold patches with roles and positions; (B) the vision-only per-hold token and 1.12M-parameter set transformer with no placement-ID embedding and no board token; (C) leave-one-board-out accuracy within ±1 V-grade: 42% mean baseline, 63% zero-shot, 67% with 20 reference grades" width="100%">
</p>

<p align="center">
  <sub><b>Figure 1. What the model sees, what it does, and why it matters.</b>
  <b>(A)</b> A climb is an unordered set of holds. Each hold has a wall position, a role (start / hand / finish / foot) and a photograph of the physical hold; the wall angle is known too. Shown here is a real Kilter Board climb (<i>Lack of Faith</i>, 11 holds, 40°) with its actual hold patches.
  <b>(B)</b> Each hold becomes a token built from geometry, role, a shared set embedding, and mask-pooled DINOv2 + DINOv3 features of its hold photo (PCA-128 → 32-d; hold scale via FiLM). <b>There is no placement-ID embedding and no board token</b>, so the model cannot memorize the hold catalog or board identity. A 4-layer, 1.12 M-parameter set transformer predicts the grade.
  <b>(C)</b> Hold one board out of training entirely: across the five leave-one-board-out targets with at least 300 test climbs, the share of climbs graded within ±1 V-grade rises from 42% (mean predictor) to 63% zero-shot, and to 67% after fitting one board-level offset from 20 reference grades. For scale, Kilter's in-domain test is 84% within ±1 V-grade. Higher is better.</sub>
</p>

## The 30-second version

| On Kilter's test set | On an unseen wall, zero-shot | On an unseen wall, +20 reference grades |
|:---:|:---:|:---:|
| **84% within ±1 V-grade** · 40% exact | **63% within ±1 V-grade** (vs 42% mean baseline<sup>†</sup>) | **67% within ±1 V-grade**<sup>†</sup> |

<sub>† Mean over the five leave-one-board-out targets with test n ≥ 300. Across all eight targets (including the two tiny boards), within ±1 V-grade accuracy goes from 43% (mean baseline) to 57% zero-shot to 68% with 20 reference grades (oracle board-offset correction: 69%).</sub>

**How to read this:** "within ±1 V-grade" means the predicted rounded grade is at most one V-grade away from the community grade (V4 vs V5 counts as a hit); "exact" means the same V-grade. The practical result: on a wall it has never seen, the model already ranks climbs sensibly (predictions correlate with true grade, Pearson 0.61–0.88) but is shifted by a board-specific difficulty offset. Collect **10–20 reference grades** from the new wall, fit **one scalar**, and within ±1 V-grade accuracy across all eight held-out walls jumps from 57% to 68% — almost closing the gap to the 69% oracle board-offset correction. No retraining, no new labels for the rest of the wall.

## Why it's interesting

- **No memorization escape hatch.** Board-specific models typically learn an embedding per hold placement and a token per board. They grade their own board well because they have memorized its hold catalog and grade scale — and they break anywhere else. This model has neither: a hold token carries only geometry, role, a shared set embedding, and visual features from the hold photo. The restriction is the point.
- **Frozen vision, tiny model, real signal.** Hold photos are encoded by off-the-shelf DINOv2-small and DINOv3 ViT-S/16 (mask-pooled, PCA-128 → 32-d) and combined with explicit geometry and wall angle. The 4-layer transformer has 1.12 M parameters; the released checkpoint is 6.5 MB.
- **Transfer is measured, and so is the fix.** Leave-one-board-out across 8 boards shows the hard part isn't ranking — it's each board's difficulty scale. The calibration curves show exactly how many labeled climbs a new gym wall needs: 10 already get most of the way, 20 approach the oracle correction.
- **Open weights and an honest trail.** Checkpoint, PCA transform, metrics, leave-one-board-out summaries and calibration curves ship together. The things that didn't work are documented too, in [`NOTES.md`](NOTES.md).

## Results at a glance

**In-domain test performance** — released 8-board model, fingerprint-grouped test splits:

| Board | Test climbs | Exact V ↑ | Within ±1 V ↑ |
|---|---:|---:|---:|
| Kilter Board Original | 9,556 | 40.5% | **84.3%** |
| Tension TB1 (layout 9) | 2,576 | 43.7% | **85.3%** |
| Tension TB2 Mirror (layout 10) | 1,703 | 44.5% | **86.2%** |
| Tension TB2 Spray (layout 11) | 1,356 | 41.3% | **84.8%** |
| Decoy | 291 | 45.7% | **87.3%** |
| Grasshopper | 686 | 49.3% | **91.4%** |
| So iLL | 75 | 46.7% | 88.0% |
| Touchstone | 33 | 33.3% | 81.8% |

Across the eight boards, the unweighted mean is **86% within ±1 V-grade** and **43% exact**. So iLL (n=75) and Touchstone (n=33) have small, noisy test sets — included for completeness. A single vision-only model with no placement IDs matches the earlier board-specific Kilter baseline on the same two metrics (84.3% vs 83.4% within ±1 V; 40.5% vs 40.1% exact) while removing the mechanism that blocked transfer.

**Unseen-wall transfer (leave-one-board-out).** For each target board, both the model and the PCA-128 transform are refit without that board; the target is then evaluated zero-shot and with a single additive offset fitted from *k* reference grades on the target board.

- **Five targets with test n ≥ 300:** within ±1 V-grade **42%** (mean baseline) → **63%** zero-shot → **67%** with 20 reference grades.
- **All eight targets:** within ±1 V-grade **43%** (mean baseline) → **57%** zero-shot → **68%** with 20 reference grades (oracle 69%); exact grade 23% zero-shot → 28% with 20 reference grades.
- **Calibration curve:** 5 reference grades already reach 65% within ±1 V-grade, 10 reach 67%, 20 reach 68% — one scalar, no retraining.
- **Where it's still hard:** Decoy and Tension TB1 show mismatch beyond a simple scale shift; So iLL and Touchstone are small and noisy.

<p align="center">
  <img src="docs/figures/fig_release_v1.png" alt="Figure 2: two panels — left: unseen-wall accuracy within ±1 V-grade for the mean baseline, zero-shot model, and 20-reference-grade calibration; right: calibration curve vs number of reference grades" width="100%">
</p>

<p align="center">
  <sub><b>Figure 2. What changes on a new wall.</b>
  <b>Left:</b> share of climbs graded within ±1 V-grade on the five held-out boards with test n ≥ 300: predicting the board's average grade (42%), the vision-only model zero-shot (63%), and after calibrating one board-level offset from 20 reference grades (67%). For reference, the same model scores 84% on its seen Kilter test set.
  <b>Right:</b> within ±1 V-grade accuracy averaged over all eight leave-one-board-out boards as a function of how many graded climbs you collect on the new wall: 57% with none, 67% with 10, 68% with 20, approaching the 69% oracle board-offset correction. Only one scalar is fitted; no model weights change.</sub>
</p>

## Get the release

[**Download release v1.0.0 →**](https://github.com/Enter-tainer/kilter-ml/releases/tag/v1.0.0)

| Asset | What it is |
|---|---|
| `kilter-ml-vision-v1.pt` | Wrapped checkpoint (6.5 MB, 1.12 M params): `{'enc': state_dict, 'cfg': config, 'version': 'v1.0.0'}` |
| `config.json` | Architecture flags, board order/offsets, feature pipeline, training config, caveats |
| `metrics.json` | In-domain metrics, LOO matrix, calibration summary, feature diagnostics |
| `pca128_hybrid.npz` | PCA-128 transform (`mean`, `components`, `explained_variance_ratio`) |
| `loo_all_summary.csv` | Leave-one-board-out zero-shot vs mean-baseline table |
| `unseen_calibration_summary.csv` | Per-board zero-shot, oracle and k-label calibration curves with ±1 V |

## Quick start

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

Board order, placement offsets and exact feature construction are in `config.json`. For any of the eight boards, build a `KilterDataset`-format climb, offset placement IDs by that board's offset, set the set index to 0 (shared set embedding), and use the matching rows of `sd["vis_table"]` and `sd["hold_table"]`.

**Using it on a new gym wall** (no retraining):

1. Tokenize climbs as above: placement IDs, roles, coordinates, angle.
2. Render 96×96 clean hold patches and silhouette masks; extract DINOv2 and DINOv3 mask-pooled features; per-board z-normalize; apply `pca128_hybrid.npz`; compute the 3-d hold-scale descriptors.
3. Extend `vis_table` / `hold_table` for the new board (see `src/eval_unseen_vision.py`).
4. Predict zero-shot, then fit one additive board offset from ~10–20 reference grades.

## Reproduce

Data preparation from Boardsesh snapshots and board artwork lives in `src/build_dataset.py`, `src/build_board.py` and `src/build_cross.py` (environment: `requirements.txt` — torch, transformers, safetensors, scikit-learn, ...). With processed board data in place:

```bash
cd src
python dino_mask_feats.py       # DINOv2 mask-pooled features (384-d)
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

LOO, calibration and sweep scripts are in `src/loo_all_boards.sh`, `src/calibrate_unseen.py` and `src/vis_*_sweep.sh`; figures come from `scripts/make_teaser_figure.py` and `scripts/make_release_figure.py`. Raw logs, exact commands and all negative results are in [`NOTES.md`](NOTES.md); the full write-up is [`PAPER.md`](PAPER.md).

## Honest caveats

- **New walls need a small anchor set.** Zero-shot ranking is useful, but absolute grades need one board-level offset estimated from ~10–20 reference grades. Without it, low-mean boards (e.g. Touchstone, Decoy) are systematically over-graded. Small target boards (So iLL n=75, Touchstone n=33) are noisy, and Decoy (n=291) is the hardest mid-sized target; raw single-seed zero-shot LOO numbers vary more than calibrated ones.
- **Hold photos are required.** MoonBoard 2016 has a usable climb split but no image-backed hold set in our pipeline, so it is not part of vision v1.
- **Frozen encoders.** DINOv2/DINOv3 features are frozen; trainable adapters, grip-type supervision, or cross-view consistency are the obvious next levers.
- **Data is not redistributed.** Climb data, grades, board catalogs and artwork belong to their communities; the repo ships code and release artifacts, not the dataset. Rebuild from public Boardsesh snapshots and board catalogs/artwork.
- **Licensing.** Code is MIT (`LICENSE`). DINOv3 weights are accessed via the non-gated `timm/vit_small_patch16_dinov3.lvd1689m` mirror under the DINOv3 license — research use; check before commercial use.

## Docs and links

| Document | What's inside |
|---|---|
| [`PAPER.md`](PAPER.md) | Technical report: full method, data construction, evaluation protocol, per-board tables |
| [`NOTES.md`](NOTES.md) | Experiment log: exact commands, calibration probes, negative results |
| [Release v1.0.0](https://github.com/Enter-tainer/kilter-ml/releases/tag/v1.0.0) | Checkpoint, config, metrics, PCA transform, calibration tables |

<p align="center">
  <sub>Thanks to Boardsesh, BoardLib, the Kilter, Tension, Decoy, Grasshopper, So iLL and Touchstone communities, Meta AI (DINOv2 / DINOv3), and Hugging Face.</sub>
</p>
