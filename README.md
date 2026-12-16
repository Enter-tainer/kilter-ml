# kilter-ml

**Predicting Kilter Board climbing difficulty from its hold set and wall angle with a small set transformer — and measuring which design choices actually matter.**

<p align="center">
  <img src="docs/figures/fig_hero.png" alt="3D rendering of the Kilter Board climb 'Crab Walk' (V5, 40 degree overhang) with holds lit by role" width="100%">
</p>

<p align="center">
  <em><b>Figure 1 — a climb, rendered.</b> A real test-split climb (<b>Crab Walk</b>, V5 at 40°) rendered on the 12×12 + kickboard wall from
  <code>placements.csv</code> coordinates (dark dots: all 692 bolt holes). Holds are lit like LEDs by role — start green, hand cyan,
  finish magenta, foot orange. The model predicts <b>20.1</b> against the community average of <b>20.0</b> (6c/V5). Inset: 40° overhang side view.</em>
</p>

## Headline results

- **Best model: 1.303 ± 0.004 test MAE** on Kilter's 1–39 difficulty-id scale (one id ≈ half a Font grade), **83.4% within ±1 V-grade**, 39.3% exact V, 65.8% within ±1 id — 3 seeds, 1.13 M parameters, ~100 s per fine-tune on one RTX 5060 Ti 16 GB.
- **Masked-hold pretraining is the biggest lever:** 1.450 → **1.303** MAE (−0.147, −10%), from 12 epochs of self-supervised pretraining on 267 k unlabeled climbs followed by a 15-epoch fine-tune. It is reproducible (1.298 / 1.303 / 1.306) and not just extra compute: a 30-epoch scratch control reaches only 1.436, and a frozen-encoder linear probe only 1.872.
- **Architecture matters less than the init:** SwiGLU is a real win (1.509 → 1.455); AttnRes + emb-norm add a small amount (→ 1.450); a d192 × L4 grid point reaches 1.440 ± 0.002 — yet the final model is the smaller d128 × L4, which is the best base for pretraining.
- **We are at the label-noise ceiling.** On near-duplicate climbs (hold-set Jaccard ≥ 0.7, same angle, n = 4,060) the community's own grades agree only 41.6% exactly and 81.9% within ±1 V (mean |ΔV| 0.83; mean |Δgrade| 1.25 id). The gap to human self-consistency is essentially closed on this split.
- **Hold identity carries the scratch model's edge, but not as a brittle lookup:** removing placement-id embeddings collapses to 1.835 (≈ the 1.870 geometry-only GBDT); holding out 5% of placements during training (42% of climbs excluded) causes no measurable in-distribution penalty (1.559 OOD vs 1.562 in-dist).

The split is grouped by hold-set fingerprint (80/10/10), so the same hold layout never straddles train and test. Target is `difficulty_average`, the community average on Kilter's 1–39 ladder (e.g. 20 = 6c/V5, 22 = 7a/V6); V is a coarser display grouping (one V covers 1–3 ids). Test set: **8,608 climb × angle rows** (52,720 distinct usable climbs overall).

| model | params | test MAE | within ±1 id | exact V | within ±1 V |
|---|---|---:|---:|---:|---:|
| mean predictor | — | 3.699 | — | — | — |
| GBDT geometry baseline (25 features) | — | 1.870 | 48.0% | 28.7% | 68.6% |
| SetEncoder, scratch (3 seeds) | 0.87 M | 1.509 ± 0.037 | 59.2% | 35.4% | 77.7% |
| + SwiGLU FFN (3 seeds) | 1.13 M | 1.455 ± 0.013 | 60.3% | 36.4% | 79.2% |
| + AttnRes + emb-norm — "combo" (3 seeds) | 1.13 M | 1.450 ± 0.020 | 60.5% | 36.3% | 79.1% |
| Best grid point · d192 × L4 (3 seeds) | 2.50 M | 1.440 ± 0.002 | 60.7% | 36.4% | 79.5% |
| + hard 692-way masked-hold MLM (3 seeds) | 1.13 M | 1.314 ± 0.005 | 65.2% | 38.6% | 83.0% |
| **+ soft-target masked-hold MLM (final, 3 seeds)** | **1.13 M** | **1.303 ± 0.004** | **65.8%** | **39.3%** | **83.4%** |

*Means ± sample std over seeds. Val is used for early stopping; test is reported at the best-val checkpoint. Full sweep tables and every run's JSON are in `NOTES.md` and `results/json/`.*

**Data refresh (2026-12-15 Boardsesh snapshot):** rebuilding on the newer `kilter/1` snapshot (396,541 climbs → 308,976 clean climbs, 94,987 usable rows, +9.8%) and retraining the same recipe (3 seeds) gives test MAE **1.307 ± 0.001**, exact V 40.1%, ±1 V 83.4% — statistically unchanged from the 1.303 ± 0.004 above (the extra 10% data is inside label noise). Details in `NOTES.md`.

**Vision-only mix (2026-12-16):** removing hold-id embeddings & board tokens and using only geometry + DINOv2 hold-patch features beats the pid mix in-domain (Kilter **1.2830** vs 1.3032) and gives the first working unseen-board zero-shot (held-out grasshopper MAE **2.13** vs mean baseline 3.10).

**Multi-board mix (2026-12-16):** joint training of 8 processed boards (Kilter, Tension TB1, TB2 Mirror, TB2 Spray, Decoy, Grasshopper, So iLL, Touchstone; disjoint pid/set embeddings as implicit board conditioning; MLM init, 15 epochs) gives 3-seed test MAE: Kilter **1.3032 ± 0.0046**, Tension TB1 1.3277 ± 0.0091, TB2 Mirror 1.1965 ± 0.0210, TB2 Spray 1.2077 ± 0.0120, Decoy 1.2395 ± 0.0597, Grasshopper 1.1148 ± 0.0334, So iLL 1.1564 ± 0.1538, Touchstone 1.4562 ± 0.0644; adding MoonBoard (9-board) gives Moon **0.6694** (mean baselines 1.58) with others unchanged. Hold-patch DINOv2 vision embeddings were built for every image-backed board (Kilter images via the Climbdex mirror, 641/692 holds covered) and tested in unseen-hold OOD setting — vision-only is best there (e.g. TB1 2.62→1.76, Decoy 1.98→1.53) while pid memorization wins in-domain; details & figure `docs/figures/fig_vision_crossboards.png` in `NOTES.md`.

## Method

<p align="center">
  <img src="docs/figures/fig_method.png" alt="Method schematic: climb frames to hold tokens, SetEncoder, regression and grade-bin heads, plus masked-hold pretraining" width="100%">
</p>

<p align="center">
  <em><b>Figure 2 — pipeline and pretraining.</b> Frame strings are tokenised into an unordered set of holds; a 4-block set transformer predicts difficulty
  through a regression head and an auxiliary 24-bin grade head. Before that, the same encoder is pretrained to reconstruct masked holds with a soft spatial target.</em>
</p>

1. **Data** (`src/build_dataset.py`, `src/featurize.py`)
   - Climb labels + hold frames: Boardsesh snapshot 2026-10-03 (`kilter1.db`, layout 1, 385,746 climbs). Frames are strings like `p1192r42p1200r43…` — placement id + role id.
   - Geometry: legacy Aurora Kilter DB (`kilter_old.db`) — 692 placements → holes (x, y in inches), role families (start/hand/finish/foot), 1–39 grade table.
   - Cleaning: drop unlisted/unparseable climbs, climbs outside 2–60 holds, climbs missing a start or finish; drop placeholder `difficulty_average == 1.0` rows; de-duplicate by hold-set fingerprint and split by it.
   - Kept: **296,790 climbs** (3.81 M hold tokens), 349,779 climb × angle samples, **86,541 usable** (ascensionist_count ≥ 5, grade 10–33): 69,227 / 8,706 / 8,608 train/val/test; 52,720 distinct climbs.
   - Per-hold tokens: x, y (m), distance to nearest hold / nearest hand / nearest foot, y-rank, plus role, set and placement-id embeddings. Global token: angle embedding + scalar, bbox features; plus a learned `[CLS]`.
2. **Model** (`src/models.py`) — `SetEncoder`: pre-norm transformer encoder over the unordered hold set + 2 global tokens (4 layers, d = 128, 4 heads), SwiGLU FFN, attention residuals (AttnRes), embedding norm, mean + `[CLS]` pooling. Heads: SmoothL1 regression on `difficulty_average` and an auxiliary 24-bin cross-entropy over grade ids 10–33 (weight 0.3). Sample weight `√log(1 + ascensionist_count)`.
3. **Masked-hold pretraining** (`src/pretrain.py`) — on **267 k unlabeled climbs (train + val only)**: mask 15% of hold tokens (all inputs zeroed), and predict each masked hold's placement, role, set and (x, y). The placement target is a **soft spatial distribution** over the 692 placements (Gaussian kernel, σ = 6 cm) plus an expected-distance term — predicting a neighbouring hole is not treated as a hard error. Then fine-tune the whole encoder + task heads for 15 epochs on grade labels.
4. **Angle curve** (`src/curve.py`, optional) — an angle-agnostic encoder + 15 learned angle tokens predicts difficulty for all 0–70° in one forward pass (MAE 1.318 vs 1.303 for the per-angle model; predicted Δ(angle) vs true Δ correlation ≈ 0.68–0.69).

## Results in detail

### Progression, ablations, and scale

<p align="center">
  <img src="docs/figures/fig_results_progression.png" alt="Bar chart of model progression from GBDT baseline to final soft-target MLM model, and scale grid of test MAE versus parameters" width="100%">
</p>

<p align="center">
  <em><b>Figure 3 — what moved the needle.</b> (a) Test MAE from the GBDT geometry baseline to the final model (bars: mean ± std over seeds; single runs shown without bars).
  (b) Scratch models across width × depth (lines connect d64/d128/d192/d256 for each depth; params on a log scale), with the d128 L4 + soft-MLM final model overlaid (dashed line: its MAE).</em>
</p>

**Reading:** SwiGLU is the one architectural change that clearly clears seed noise (1.509 → 1.455). AttnRes and emb-norm each help by roughly 0.03 but overlap with SwiGLU, so the combo lands at 1.450. Scaling buys little: d192 × L4 is the best scratch grid point (1.440 ± 0.002), d256 and L6 add nothing, and d64 loses ~0.05. At that point `d192` pretrain→fine-tune gets worse than `d128` (1.334 vs 1.314) despite better MLM accuracy — the final model stays d128 × L4, 1.13 M params.

### The final model on the test set

<p align="center">
  <img src="docs/figures/fig_results_test.png" alt="Four-panel test results: per-angle MAE bars, predicted vs true hexbin, residual histogram, and calibration plot" width="100%">
</p>

<p align="center">
  <em><b>Figure 4 — behaviour of the final model</b> (8,608 test climb × angle rows). (a) Test MAE at each wall angle; the 40° bar is highlighted (2,595 test rows),
  and sparse angles 65–70° are grey. (b) Parity hexbin against a perfect-prediction diagonal. (c) Residual distribution with the Laplace(b = 1.18) scale predicted by the
  optional heteroscedastic head. (d) Calibration: binned observed mean versus predicted difficulty (error bars: 95% CI of the bin mean).</em>
</p>

**Reading:** accuracy is flat across the well-populated angles (1.24–1.35 MAE) and only degrades where labels are scarce (65–70°, n = 28 / 69). Calibration is close to the identity (fit slope 0.98), and residuals are centred on zero (mean −0.02) with the median absolute error ≈ 1.03 id. The residual spread is what a label-noise floor of ~1 grade predicts; the predicted Laplace scale (b ≈ 1.18) is consistent with the 1.25 id disagreement between near-duplicate climbs.

### Example climbs and angle response

<p align="center">
  <img src="docs/figures/fig_demo_climbs.png" alt="Three example climbs shown as 2D board diagrams with predicted versus true grade, plus angle curve and grade-bin distribution for the featured climb" width="100%">
</p>

<p align="center">
  <em><b>Figure 5 — three test climbs, and one climb across every angle.</b> Top: 2D board diagrams of three test climbs at 40° with holds colored by role
  (green start, cyan hand, magenta finish, orange foot); predicted difficulty is compared with the community label. Bottom-left: the featured climb
  (<b>Children Under the Stairs</b>) queried with the final model at all 15 angles (0–70°) against its observed community labels; band = ±1.25 id label-noise scale.
  Bottom-right: the softmax distribution of the auxiliary 24-bin grade head at 40° (P(grade 19–21) = 51%, E[grade] = 19.7).</em>
</p>

The angle curve is computed by simply querying the per-angle checkpoint at each 5° step for the same hold set — no curve model required. Its predicted slope tracks the observed rise from ~V3 at 0° to ~V6 at 55–60°; the dedicated joint curve model (`src/curve.py`) predicts the whole curve in one forward pass with test MAE 1.318 (within ~0.015 of the per-sample model).

## Cross-board: Kilter → Tension (first results)

Tension layout 9 (same Aurora-era format, 303 placements, 72,868 climbs → 67,958 cleaned; 26,691 usable
climb×angle rows, train 21,416 / val 2,699 / test 2,576) built with `src/build_cross.py` and evaluated
with the Kilter model / fine-tuned models (`src/cross_eval.py`, `src/cross_sweep.sh`):

| setting | Tension test MAE | exact V | ±1 V |
|---|---:|---:|---:|
| mean predictor | 3.485 | — | — |
| zero-shot Kilter model (hold-id embedding zeroed / mean) | 3.045 / 3.145 | 0.196 / 0.182 | 0.505 / 0.482 |
| Tension from scratch (2 seeds) | 1.509 | 0.390 | 0.799 |
| + Kilter soft-MLM pretrain init (2 seeds) | 1.415 | 0.389 | 0.823 |
| + Kilter supervised final init (3 seeds) | **1.373 ± 0.030** | 0.402 | 0.828 |
| **10% Tension data, step-matched** (630 optim steps, 1 seed) | | | |
| scratch | 1.853 | 0.321 | 0.733 |
| + Kilter MLM init | 1.667 | 0.367 | 0.755 |
| + Kilter supervised init | **1.649** | 0.368 | 0.756 |

Zero-shot does not transfer (different hold identities and layout) — it barely beats the mean predictor.
But **initialising from Kilter weights helps Tension fine-tuning**: 1.509 → 1.415 (MLM encoder) → 1.373
(supervised final, 3 seeds; −0.14 MAE) and the gain is largest in the low-data regime (−0.20 on 10% of
Tension data with matched optimizer steps).

## Key findings

- **Masked-hold pretraining is the biggest lever: 1.450 → 1.303 MAE (−0.15)**, 3 seeds 1.298 / 1.303 / 1.306. It is not "just more epochs" (30-epoch scratch control: 1.436) and the frozen-encoder linear probe is only 1.872 — the whole encoder must be fine-tuned. Hard 692-way placement CE: 1.314; **soft spatial target: 1.303**.
- **SwiGLU FFN: 1.509 → 1.455** (real, 3 seeds). AttnRes + emb-norm: ~0.03 each. QK-norm / layer-scale / short conv / more heads: within seed noise. Scale grid (d64–d256, L2–L6): d192 L4 best scratch (1.440), d256 no further gain; the final model is d128 L4 (1.13 M) — best when pretraining.
- **Hold identity matters, in aggregate:** removing placement-id embeddings collapses to 1.835 (≈ GBDT geometry 1.870); holding out 5% of placements (42% of climbs excluded from training) causes **no measurable drop** (1.559 OOD test vs 1.562 in-dist) — the signal is aggregate, not a brittle lookup. Cross-board transfer still needs a hold-type / visual embedding to replace ids.
- **Uncertainty is sensible:** a heteroscedastic Laplace head (μ, scale) leaves MAE unchanged (1.301–1.305) but predicts a mean scale ≈ 1.18, matching the empirical near-duplicate label noise (~1.25 id).
- **The angle→grade shift is learnable, not extrapolable:** same climb at different angles is predictable in-distribution, but leave-one-angle-out (train 40° → test 30°/50°) gives MAE 3.4 / 7.0; the model cannot extrapolate an angle shift it never saw.
- **Little room for retrieval:** only ~6% of climbs have a Jaccard ≥ 0.7 near-duplicate (1% exact), and twin labels disagree by ~1.25 id on average → the label-noise floor is ≈ 1 grade step.

## What didn't work (or didn't matter)

- **Placement-free variants:** removing placement ids → 1.835; pid-dropout 0.5 gave no gain (1.534).
- **Auxiliary loss & weighting tweaks:** CE weight 0 / 0.3 / 1.0, sample weighting none / √log / log, min-asc=2 (2× noisier data): all within seed noise.
- **Most architectural knobs:** QK-norm, layer-scale, short conv, 8 heads, translations/3D gravity-frame coordinates (`rel`, `world3d`: ±0.003) — no in-distribution change. Kept `world3d` for future curved-wall work, not needed on flat boards.
- **Angle-Film / mean pooling:** small scratch wins (~0.02–0.03) but do not stack with pretraining (1.316 vs 1.314).
- **Hard 692-way placement CE:** slightly worse than the soft Gaussian-kernel target (1.314 vs 1.303).
- **Pretrained d192:** worse after fine-tuning (1.334 vs 1.314) despite a better MLM loss.
- **Leave-one-angle-out:** train on 40° only → 30° / 45° / 50° MAE 3.4 / 5.0 / 7.0. The failure is the unseen label shift (30°−40° = −1.25 id, 50°−40° = +1.24 id), not geometry.
- **Frozen encoder + linear head:** 1.872 — pretraining provides a good initialization, not a linearly readable grade embedding.
- **Grade-conditioned masked-hold pretraining** (extra grade-bin token during pretraining, unknown at inference): 1.304 ± 0.005 vs 1.307 ± 0.001 unconditional — no gain.
- **KL to a Gaussian-soft grade target** (σ = 1.2 ids over the 24 bins, i.e. distributional target): 1.310 ± 0.003 vs hard CE 1.307 ± 0.001 — no gain.

## Roadmap

- Hold-type / visual embedding (hold photos → DINOv2/CLIP + attribute labels) → replace placement-id signal for Kilter→Tension / MoonBoard; first Tension results are in the Cross-board section (zero-shot fails, pretrained init helps).
- Grade-conditioned or co-training MLM (feed difficulty into pretraining) and CORAL / neighbour-smoothed distribution targets.
- Synthetic curved-wall pretraining (unlabeled warps; no labels needed) + `world3d` coordinates.
- Angle-normalized curve parametrisation (base grade + slope) to cover low-label angles (65–70°) and enable unseen-angle generalisation.
- Calibrate predicted scale against ascensionist count / vote spread.

## Repo layout

```
src/
  build_dataset.py    # cleaning + join + fingerprint-grouped split -> data/processed/
  featurize.py        # per-token geometric features cache
  sanity_plot.py      # render parsed climbs (reports/sanity_climbs.png)
  baseline_gbdt.py    # sklearn HistGradientBoosting geometric baseline
  dataset.py          # torch Dataset (climb x angle samples, padded collate, coord modes, OOD/angle filters)
  models.py           # SetEncoder (SwiGLU / AttnRes / emb-norm / angle-FiLM / NLL / mask-flag flags)
  train.py            # train/eval loop, per-angle metrics, writes results/json/
  pretrain.py         # masked-hold pretraining (hard placement CE or soft distance-kernel target)
  curve.py            # climb -> full angle-difficulty curve model
  make_ood_split.py   # unseen-placement OOD probe (hold out 5% of placements)
  eda_angles.py, eda_neardupe.py, eda_twin_v.py   # data analysis scripts
  summarize_results.py # aggregate results/json by tag
  run_sweep*.sh       # exact commands for every experiment batch
  run_v2.sh           # 2026-12-15 snapshot rebuild + retrain (data/processed_v2)
  tension2.sh         # Tension extra seeds + step-matched 10% few-shot
  gradecond_v2.sh     # grade-conditioned masked-hold pretraining + fine-tune
  build_cross.py      # Tension layout-9 processed dataset (cross-board)
  build_board.py      # generic snapshot+catalog -> processed dataset (e.g. MoonBoard 2016)
  mix_train.py        # joint Kilter+Tension(+MoonBoard) training, board-offset pid/set emb, mirror aug
  make_tension_patches.py / dino_hold_feats.py / vision_train.py  # hold-patch visual embedding (DINOv2) + unseen-hold OOD experiment
  make_kilter_patches.py / make_tension_tb2_patches.py / fetch_cross_board_images.py / cross_vision_pipeline.py  # Kilter/TB2/decoy/grasshopper/soill/touchstone patch+DINO pipelines
  cross_eval.py       # zero-shot Kilter->Tension eval (hold-id embedding zeroed/mean)
  cross_sweep.sh      # Tension scratch / pretrained-init / few-shot runs
  check_memorization.py # train-val-test gap + near-duplicate leakage diagnostics
scripts/
  make_figures.py     # regenerate docs/figures/ (hero 3D board + results + demo + schematic)
docs/figures/         # README figures (PNG, 200 dpi)
app/                  # standalone CLI: grade a climb from its frames string (+ optional angle curve)
notes/                # data_update_survey.md — newer Boardsesh snapshots, new Kilter API, BoardLib status
results/json/         # one JSON per run (config + metrics)
results/preds_final_s0.npz  # train/val/test predictions of the final model (seed 0)
ckpt/                 # local checkpoints (gitignored): final_s0.pt, mlm_soft.pt, ...
reports/              # sanity plot
NOTES.md              # detailed data notes, protocol, full sweep tables, findings, log
REPORT.md             # overnight research report
```

## Setup

```bash
uv venv && uv pip install -r requirements.txt   # or: pip install -r requirements.txt
# needs torch, numpy, pandas, pyarrow, scikit-learn, matplotlib
```

Data (not redistributed here; ~460 MB, both public):

```bash
mkdir -p data
# 1) Boardsesh snapshot (layout 1, 2026-10-03) — see the manifest for other boards/layouts:
curl -s https://boardsesh-board-snapshots.t3.tigrisfiles.io/board-snapshots/v1/manifest.json | head -c 400
curl -L -o data/kilter1.db \
  https://boardsesh-board-snapshots.t3.tigrisfiles.io/board-snapshots/v1/kilter/1/2026-10-03T07-15-35-620Z.db
# 2) Legacy Aurora Kilter DB (geometry lookup): just the bundled SQLite from the last Kilter APK.
uv run --with boardlib boardlib database kilter data/kilter_old.db   # no username -> skips server sync
```

> A newer Boardsesh snapshot exists: formatVersion-2 gzip manifest
> (`https://snapshots.boardsesh.com/board-snapshots/v1-gzip/manifest.json`), `kilter/1` built 2026-12-15
> with 396,541 climbs (85.8 MB gz, schema 16). Tension layout 9 snapshot + cross-board scripts live under
> `data/cross/` / `src/build_cross.py`. See `notes/data_update_survey.md` for the survey of snapshots and
> the new Kilter API (ToS caveats included).


Build the processed dataset:

```bash
cd src
PY=python   # python with torch + deps
$PY build_dataset.py      # climbs.parquet / tokens.npz / samples.parquet / placements.csv / difficulty_grades.csv
$PY featurize.py          # token_feats.npy / climb_feats.npy
$PY sanity_plot.py && $PY baseline_gbdt.py   # sanity render + GBDT baseline
```

## Reproduce the final model

```bash
cd src
# 1) soft-target masked-hold pretraining (12 epochs, ~7 min on RTX 5060 Ti 16G)
python pretrain.py --dim 128 --layers 4 --epochs 12 --batch 512 --lr 5e-4 --soft --out ckpt/mlm_soft.pt
# 2) fine-tune (15 epochs, ~100 s per seed)
python train.py --dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 \
    --swiglu --attnres --emb-norm --pretrained ../ckpt/mlm_soft.pt --seed 0 --tag final
# optional: full angle curve model
python curve.py --dim 128 --layers 4 --pretrained ../ckpt/mlm_soft.pt --tag curve_ft_soft
# inspect all results
python summarize_results.py
```

Regenerate the README figures (reads the processed data, `results/json/`, `results/preds_final_s0.npz` and `ckpt/final_s0.pt` for the demo angle curve):

```bash
python scripts/make_figures.py                  # all figures
python scripts/make_figures.py hero results_a   # or a subset
```

## Data & license

Code is MIT-licensed (see `LICENSE`). The dataset is not included in this repo: climb data and grades belong to Kilter / Aurora-era boards and are obtained from the public Boardsesh snapshot mirror and the legacy Kilter APK (via `boardlib`); they are used here for research. Thanks to Boardsesh, BoardLib, and the Kilter data community.
