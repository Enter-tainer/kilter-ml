# kilter-ml — Kilter Board difficulty prediction

Predicting the difficulty of a Kilter Board climb from its hold set (+ wall angle) with a small
set-transformer. Research repo: data cleaning, feature pipeline, ablations, and a
**masked-hold pretraining** scheme that gives a large, reproducible gain.

**Best model (1.13M params, ~100 s training on one consumer GPU):**

| model | test MAE (Kilter id scale) | exact V | ±1 V | ±1 id |
|---|---|---|---|---|
| GBDT geometry baseline (25 features) | 1.870 | 28.7% | 68.6% | 48.0% |
| SetEncoder, scratch (3 seeds) | 1.509 ± 0.037 | 35.4% | 77.7% | 59.2% |
| + SwiGLU + AttnRes + emb-norm | 1.450 ± 0.020 | 36.3% | 79.1% | 59.8% |
| **+ soft-target masked-hold pretraining → fine-tune** | **1.303 ± 0.004** | **39.3%** | **83.4%** | **65.8%** |

The evaluation split is grouped by hold-set fingerprint (80/10/10), so the same hold layout never appears
in both train and test. Target is `difficulty_average` — the community average on Kilter's own 1–39
difficulty ladder (lowercase-Font sub-grades, e.g. 20 = `6c/V5`, 22 = `7a/V6`); V is a coarser display
grouping (one V covers 1–3 ids).

For comparison, on **near-duplicate climb pairs** (hold-set Jaccard ≥ 0.7, same angle, n=4,060) the
community's own grades agree only 41.6% exactly / 81.9% within ±1 V (mean |ΔV| 0.83) — the model is
essentially at the label-noise ceiling.

## How it works

1. **Data** (`src/build_dataset.py`, `src/featurize.py`)
   - Climb labels + hold frames: Boardsesh snapshot 2026-10-03 (`kilter1.db`, layout 1, 385,746 climbs).
     Frames are strings like `p1192r42p1200r43...` — placement id + role id.
   - Geometry: legacy Aurora Kilter DB (`kilter_old.db`) — 692 placements → holes (x, y in inches),
     role families (start/hand/finish/foot), 1–39 grade table.
   - Cleaning: drop unlisted/unparseable/climbs outside 2–60 holds/missing start or finish; drop
     placeholder `difficulty_average == 1.0` rows; de-duplicate by hold-set fingerprint and split by it.
   - Kept: 296,790 climbs (3.81M hold tokens), 349,779 (climb × angle) samples, **86,541 usable**
     (ascensionist_count ≥ 5, grade 10–33): 69,227 / 8,706 / 8,608 train/val/test. 52,720 distinct climbs.
   - Per-hold tokens: x, y (m), distance to nearest hold / nearest hand / nearest foot, y-rank, role /
     set / placement-id embeddings. Global: angle embedding + scalar, bbox features, `[CLS]`.
2. **Model** (`src/models.py`) — `SetEncoder`: pre-norm transformer encoder (4 layers, d=128, 4 heads)
   over the unordered hold set + 2 global tokens, SwiGLU FFN, attention residuals, embedding norm,
   mean + `[CLS]` pooling. Heads: SmoothL1 regression on `difficulty_average`, auxiliary 24-bin CE
   (grade ids 10–33). Sample weight `sqrt(log1p(ascensionist_count))`.
3. **Masked-hold pretraining** (`src/pretrain.py`) — on 267k unlabeled climbs (train+val only):
   mask 15% of hold tokens (all inputs zeroed), predict the masked hold's placement, role, set, (x, y).
   The placement target is a **soft spatial distribution** over the 692 placements (Gaussian kernel,
   σ = 6 cm) plus an expected-distance term — predicting a neighbouring hole is not treated as a hard error.
   Then fine-tune the whole encoder + task heads for 15 epochs on grade labels.
4. **Angle curve** (`src/curve.py`, optional) — an angle-agnostic encoder + 15 learned angle tokens
   predicts difficulty for all 0–70° in one forward pass (MAE 1.318 vs 1.303 for the per-angle model;
   predicted Δ(angle) vs true Δ correlation ≈ 0.68).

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
results/json/         # one JSON per run (config + metrics)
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

## Key findings

- **Masked-hold pretraining is the biggest lever: 1.450 → 1.303 MAE (−0.15), 3 seeds 1.298/1.303/1.306.**
  It is not "just more epochs" (30-epoch scratch control: 1.436) and the frozen-encoder linear probe is
  only 1.872 — the whole encoder must be fine-tuned. Hard 692-way placement CE: 1.314; **soft spatial
  target: 1.303**.
- SwiGLU FFN: 1.509 → 1.455 (real, 3 seeds). AttnRes + emb-norm: ~0.03 each. QK-norm / layer-scale /
  short conv / more heads: within seed noise. Scale grid (d64–d256, L2–L6): d192 L4 best (1.440), d256
  no further gain; final model is d128 L4 (1.13M) — best when pretraining.
- Hold identity matters: removing placement-id embeddings collapses to 1.835 (≈ GBDT geometry 1.870);
  holding out 5% of placements (42% of climbs excluded from training) causes **no measurable drop**
  (1.559 OOD test vs 1.562 in-dist) — the signal is aggregate, not a brittle lookup. Cross-board transfer
  still needs a hold-type / visual embedding to replace ids.
- Distributional (heteroscedastic Laplace, μ+scale) head: MAE unchanged, but mean predicted scale
  ≈ 1.18 matches the empirical label noise (~1.25 id).
- Translation-invariant / 3D gravity-frame coordinates (x, y·cosθ, y·sinθ) are implemented
  (`--coord-mode rel|world3d`) but do not change in-distribution accuracy on flat boards.
- Leave-one-angle-out fails (train 40° → 30°/50° MAE 3.4/7.0): the model cannot extrapolate the
  angle→grade shift it never saw.
- Near-duplicate analysis: only ~6% of climbs have a Jaccard ≥0.7 twin (1% exact), and twin labels
  disagree by ~1.25 id on average → little room for kNN retrieval; label noise floor ≈ 1 grade step.

## Roadmap

- Hold-type / visual embedding (hold photos → DINOv2/CLIP + attribute labels) → Kilter→Tension / MoonBoard
  zero-shot and few-shot; the Boardsesh manifest already lists tension/moonboard snapshots.
- Grade-conditioned or co-training MLM (feed difficulty into pretraining) and
  CORAL / neighbor-smoothed distribution targets.
- Synthetic curved-wall pretraining (unlabeled warps; no labels needed) + `world3d` coords.
- Angle-normalized curve parametrisation (base grade + slope) to cover low-label angles (65–70°).

## Data & license

Code is MIT-licensed (see `LICENSE`). The dataset is not included in this repo: climb data and grades
belong to Kilter / Aurora-era boards and are obtained from the public Boardsesh snapshot mirror and the
legacy Kilter APK (via `boardlib`); they are used here for research. Thanks to Boardsesh, BoardLib, and
the Kilter data community.
