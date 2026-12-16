# Kilter ML — research notes

Target: model that predicts Kilter Board climb difficulty from the hold set (set of holds + roles + angle),
with an eye toward **generalizing to other boards** (Tension, MoonBoard, ...) later.

## Data

Sources (data/):
- `kilter1.db` — Boardsesh snapshot 2026-10-03, `kilter/1` (layout 1): `board_climbs` + `board_climb_stats`.
  Obtained from `https://boardsesh-board-snapshots.t3.tigrisfiles.io/board-snapshots/v1/manifest.json`.
- `kilter_old.db` — last Aurora-era Kilter DB (`boardlib database kilter`, climbs to 2026-01):
  geometry lookup only: `placements` (layout 1: 692) → `holes(x,y)` (inches), `placement_roles`, `difficulty_grades`.

Units: hole coordinates are **inches** on a 12x12+kickboard board (x∈[-20,164], y∈[4,176]);
board sizes vary (7x10 / 8x12 / 12x12 ±kickboard / 12x14 / 16x12), so **do not normalize by board size**.
World frame: `x` lateral, `y` along wall; gravity decomposition `h=y·cosθ`, `n=y·sinθ`.

Roles: role ids come in families (12/20/24/28/32/42=start, 13/…/43=hand, 14/…/44=finish, 15/…/45=foot),
mapped to 4 classes start/hand/finish/foot. `sets`: Bolt Ons (1), Screw Ons (20).

Build: `python src/build_dataset.py` → `data/processed/`:
- `climbs.parquet` — 296,790 climbs (layout 1, listed, non-draft/hidden, 2–60 holds, ≥1 start & ≥1 finish)
- `tokens.npz` — CSR token arrays: `offsets`, `placement` (int16, 0..691), `role` (int8 0..3), `set_id`, `x_in`, `y_in`
  (3,809,579 tokens; mean 12.84 holds/climb, median 12, p95 23)
- `samples.parquet` — 349,779 (climb × angle) rows with `difficulty_average`, `display_difficulty`,
  `ascensionist_count`, `quality_average`, `benchmark_difficulty`, `grade_id`, `v_grade`, `split`,
  `label_valid`, `usable` (= ascensionist_count≥5 & grade_id 10..33)
- `placements.csv`, `difficulty_grades.csv`, `build_log.json`

### Cleaning decisions (and why)
- drop `is_listed=0` (88,745), n_holds outside 2..60 (209), no start/finish (2), parse failures (0).
- `difficulty_average == 1.0` placeholder junk: 111 usable rows dropped via `label_valid` (grade_id 10..33).
- duplicate hold-sets: 2,631 climbs in 1,221 groups share an exact `fp = sha1(sorted(placement:role))`.
  **Split is grouped by fp** so a hold set never straddles train/val/test.
- split: fp-grouped 80/10/10 (seed 42) → usable 69,227 train / 8,706 val / 8,608 test (52,720 distinct climbs).
- sanity: parsed hole bounds equal `board_climbs.edge_{left,right,bottom,top}` for 500/500 random climbs;
  rendered 12 climbs to `reports/sanity_climbs.png` (start low, finish top, feet orange — all plausible);
  all placement ids resolve (0 missing over 20k climbs).

### Stats snapshot
- angles: 40° 111,574 · 45° 47,611 · 30° 46,569 · 50° 41,982 · 35° 22,224 · 20° 19,855 (all samples)
- usable grade_id distribution peaks V3 12,904 / V4 11,923 / V5 11,856 / V6 8,215 / V8 7,978
- ascensionist_count (usable): median 12, p90 138, p99 3,650, max 99,680 → use log/sqrt sample weights
- difficulty scale: `difficulty_average` continuous on Kilter 1–39 id ladder (Font lowercase ↔ V; see `difficulty_grades.csv`)
  V groups: V0=10–12, V1=13–14, V2=15, V3=16–17, V4=18–19, V5=20–21, V6=22, V7=23,
  V8=24–25, V9=26, V10=27, V11=28, V12=29, V13=30, V14=31, V15=32, V16=33

## Baseline (tabular, HistGradientBoosting, leakage-free geometry features only)

`python src/baseline_gbdt.py` — 25 features (hold counts per role, bbox, nearest-neighbour reaches,
y-sorted max gap, foot distance, density, angle, world-frame decompositions).
Model: HGB(max_iter=400, lr=0.05, leaves=31, min_samples_leaf=60, l2=1.0, early_stopping on 10% of train).

| split | MAE (id) | within±1 id | exact V | within±1 V |
|---|---|---|---|---|
| train | 1.642 | 54.5% | 33.5% | 74.3% |
| val | 1.868 | 48.1% | 28.7% | 69.0% |
| test | 1.870 | 48.0% | 28.7% | 68.6% |

Per-angle test MAE: 40° 1.90, 45° 1.91, 50° 2.04, 30° 1.79, 35° 1.77, 20° 1.73.
Mean-predictor MAE 3.70. (Larger HGB overfits: train 1.35 / test 1.86 with leaves=63/max_iter=600.)

These numbers match the published Kilter tabular baseline (psark007: MAE ~1.89, within ±1 V ~68.7%)
so the pipeline looks sound.

## Research protocol
- **Noise bar first**: 3 seeds per config; report mean ± std. Treat |Δ| < ~2σ_seed as no effect.
- Grouped split by fingerprint (no leakage). Val for model selection, test only for final numbers.
- Metrics: MAE on `difficulty_average` (id units); within±1 id; exact V / within±1 V; per-angle breakdown.
- Features must not use label-derived aggregates (`ascensionist_count`, `quality`, hold-grade means) as inputs;
  they may be used as sample weights / auxiliary targets only.
- Ablation protocol (from SWE-PreTrain): when removing a component, refill params to keep non-embedding
  param count matched; otherwise you're measuring capacity.

## Hypotheses / experiment queue
- H1 Set encoder (DeepSets/SetTransformer over hold tokens) beats GBDT (target: test MAE < 1.80, ±1V > 71%).
- H2 Embedding granularity: geometry-only vs +placement-id vs +role embeddings vs +set. Does placement id
  memorize layout 1 (and hurt cross-board transfer)?
- H3 Hold embedding dropout (p=0.3–0.5) improves robustness / cross-board zero-shot.
- H4 Multi-task heads help: ordinal grade CE (CORAL/CE) + quality + log-asc auxiliary.
- H5 "Sequence" ordering hypothesis is false: canonical order vs reversed vs random permutation gives
  same score as set encoder (i.e. no sequence signal exists).
- H6 Architecture tricks from SWE-PreTrain ablation, tested with matched params & 3 seeds:
  embedding norm, attention residual, short conv on token mixer, QK-norm, SwiGLU, mHC (n=2/4, static/dynamic).
- H7 Scale grid: d ∈ {64, 128, 192}, layers ∈ {2, 4, 6}, heads ∈ {2, 4}, pooling ∈ {cls, mean, attn-pool}.
- H8 Label noise: weight = f(ascensionist_count); curriculum (asc≥5 → asc≥1); estimate noise ceiling.
- H9 Masked-hold pretraining (BERT-style) on all 296k climbs, fine-tune grade — helps or not?
- H10 Cross-board: zero-shot and few-shot Kilter→Tension (snapshot tension/9 available) → which
  features transfer (world coords, angle, hold type)? Needs hold-type proxy (we lack hold shapes for now).

## Neural set encoder — first sweep (15 epochs, batch 512, lr 5e-4, ce_weight 0.3)

Protocol: `src/train.py`, fp-grouped split, target `difficulty_average`, loss = weighted SmoothL1(β=1)
+ 0.3·CE(24 grade bins 10..33), w = sqrt(log1p(asc)) normalized. val used for early stop (best epoch),
test reported at best-val checkpoint. 3 seeds for the base config only; single seed for the grid.

| tag | params | val MAE | test MAE | test ±1V | test exactV |
|---|---|---|---|---|---|
| d128 L4 (3 seeds) | 0.87M | 1.466±0.020 | 1.509±0.037 | 0.777±0.011 | 0.354±0.010 |
| d128 L2 | 0.48M | 1.454 | 1.508 | 0.777 | 0.344 |
| d192 L4 | 1.92M | 1.436 | 1.487 | 0.786 | 0.358 |
| d64 L4 | 0.24M | 1.461 | 1.528 | 0.775 | 0.347 |
| d64 L2 | 0.14M | 1.493 | 1.547 | 0.766 | 0.342 |
| **no placement ids** (geometry only) | 0.85M | 1.844 | 1.835 | 0.693 | 0.303 |
| pid-dropout 0.5 | 0.87M | 1.486 | 1.534 | 0.770 | 0.348 |

Baseline GBDT: test MAE 1.870, ±1V 0.686, exactV 0.287.

Findings so far:
- Neural set encoder beats GBDT clearly (1.51 vs 1.87 MAE; ±1V 78% vs 69%).
- **Everything above the GBDT-geometry level comes from placement-id embeddings**: removing them
  collapses to 1.835 test / 0.693 ±1V, which matches the GBDT geometry-only baseline (1.87). That is the
  key limitation for cross-board transfer: our encoder currently memorises layout-1 hold identities,
  not hold affordance. Hold-type/visual embeddings become the critical path for generalization.
- Depth is cheap: L2 ≈ L4 at d=128; width buys a little (d192 → 1.487). 0.14M param d64L2 already 1.547.
- pid-dropout 0.5: within noise-ish of base val (1.486) but test slightly worse (1.534) — will retest
  with id-dropout variants (0.2/0.8) and with type-embedding experiments.

Timing: ~7–8 s/epoch (batch 512, 69k train rows, 5060 Ti 16G), 15 epochs ≈ 100–115 s per run.
Seed noise (base config, 3 seeds): test MAE std ≈ 0.037, ±1V std ≈ 0.011 — treat smaller deltas as noise.

## Sweep 2 (single seed 0 each, 15 ep; seed noise ±0.037)

| arm | val MAE | test MAE | test ±1V | test exactV | note |
|---|---|---|---|---|---|
| base (seed0) | 1.453 | 1.514 | 0.777 | 0.349 | |
| ce0 (no grade-bin CE) | 1.448 | 1.501 | 0.778 | 0.349 | no gain |
| ce1 (λ=1.0) | 1.443 | 1.494 | 0.781 | 0.353 | maybe tiny |
| weighting none | 1.442 | 1.496 | 0.782 | 0.352 | same as sqrtlog |
| weighting log | 1.455 | 1.500 | 0.782 | 0.356 | no diff |
| qk-norm | 1.454 | 1.500 | 0.779 | 0.351 | no diff (stable already) |
| **swiglu** | **1.420** | **1.452** | **0.787** | **0.366** | best single change |
| emb-norm | 1.444 | 1.488 | 0.784 | 0.350 | slight |
| layerscale | 1.453 | 1.503 | 0.778 | 0.351 | no diff |
| attnres | 1.442 | 1.479 | 0.781 | 0.357 | slight |
| shortconv | 1.449 | 1.514 | 0.778 | 0.345 | no diff |

Read: most single-arm deltas are inside seed noise; only swiglu looks promising (needs 3-seed confirm).

## Unseen-hold OOD probe (`src/make_ood_split.py 0.05`)
- 5% placements (35/692) held out; 123,792/296,790 climbs (42%) touch a held-out hold.
- Train/val exclude all touching climbs; OOD test = climbs that touch ≥1 held-out placement (usable samples ~36k).
- Question: how much does the model degrade when those placement ids are literally unseen?
- Runs: `ood_base` (train excl, test on OOD climbs), `excl_base` (train excl, test on normal split).

## Sweep 3 — 3-seed confirmation + OOD probe

3 seeds each (u=seed noise ±0.037 test MAE for base):

| arm | params | val MAE | test MAE | test ±1V | exactV |
|---|---|---|---|---|---|
| base d128L4 | 0.87M | 1.466±0.020 | 1.509±0.037 | 0.777±0.011 | 0.354±0.010 |
| **swiglu** | 1.13M | 1.412±0.012 | **1.455±0.013** | 0.792±0.005 | 0.364±0.002 |
| attnres | 0.87M | 1.433±0.008 | 1.480±0.004 | 0.783±0.003 | 0.357±0.002 |
| emb-norm | 0.87M | 1.435±0.010 | 1.479±0.008 | 0.785±0.003 | 0.355±0.005 |
| ce1 (λ=1.0) | 0.87M | 1.434±0.008 | 1.482±0.011 | 0.785±0.004 | 0.351±0.002 |
| **combo** (swiglu+attnres+embnorm) | 1.13M | 1.417±0.020 | **1.450±0.020** | 0.791±0.007 | 0.363±0.003 |

- SwiGLU is a real win (not seed noise). attnres / emb-norm / ce1 each small (~0.03), combo ≈ swiglu alone.
- OOD probe (5% placements unseen, train excludes touching climbs):
  - `ood_base` (unseen-hold test): test MAE 1.559, ±1V 0.773, exactV 0.355
  - `excl_base` (same model, normal test subset): test MAE 1.562, ±1V 0.754, exactV 0.340
  - → **no measurable penalty from unseen placement ids** (a climb has ~13 holds; at most 1–2 are unseen).
    Consistent with noids (all ids gone → 1.835): hold-id signal is useful in aggregate but not a brittle
    per-hold lookup table; geometry carries most of the rest. Still, cross-board will need a replacement
    for the id signal (hold-type embedding) to recover the ~0.3 MAE it supplies.

New default config for further sweeps: `--swiglu --attnres --emb-norm` ("combo").

## Near-duplicate climbs (EDA, `src/eda_neardupe.py`)
Hold-set Jaccard over usable climbs (placeholder roles ignored):
- J≥0.7: 3,256 pairs, 3,152 climbs (6.0% of 52,720); J≥0.8: 4.1%; J≥0.9: 2.1%; J=1.0: 519 climbs (1.0%)
- same-angle near-dupe pairs (J≥0.7): |Δgrade| mean 1.25, median 0.97, within1 57%, within2 81%
  vs random same-angle pairs mean 5.19. → near-identical climbs still differ ~1 grade (voter noise /
  near-dup isn't identical), so the label noise floor for MAE is probably ~0.8–1.0.
- Implication: few exact twins → retrieval/kNN prior helps only a minority; a distribution target is still
  the right call for noise modelling (predict σ / ordinal CDF), and soft spatial MLM target makes more sense
  than hard placement CE.

## Sweep 4 — grid over dim × layers (combo arch, 1 seed each) + extras

| d×L | params | val MAE | test MAE | test ±1V | exactV |
|---|---|---|---|---|---|
| d64 L2 | 0.17M | 1.444 | 1.501 | 0.783 | 0.346 |
| d64 L4 | 0.30M | 1.432 | 1.489 | 0.780 | 0.351 |
| d64 L6 | 0.44M | 1.430 | 1.483 | 0.784 | 0.351 |
| d128 L2 | 0.60M | 1.424 | 1.489 | 0.782 | 0.356 |
| d128 L4 | 1.13M | 1.432 | 1.465 | 0.787 | 0.359 |
| d128 L6 | 1.66M | 1.426 | 1.457 | 0.790 | 0.356 |
| d192 L2 | 1.32M | 1.427 | 1.469 | 0.787 | 0.356 |
| **d192 L4** | 2.50M | 1.424 | **1.439** | 0.796 | 0.367 |
| **d192 L6** | 3.68M | **1.412** | 1.441 | 0.794 | 0.368 |
| d256 L2 | 2.32M | 1.448 | 1.489 | 0.778 | 0.357 |
| d256 L4 | 4.42M | 1.419 | 1.464 | 0.789 | 0.361 |
| d256 L6 | 6.52M | 1.426 | 1.452 | 0.794 | 0.368 |
| extras @d128 L4 | | | | | |
| heads=8 | 1.13M | 1.426 | 1.471 | 0.787 | 0.365 |
| pool=mean | 1.11M | 1.411 | 1.448 | 0.792 | 0.361 |
| **angle-Film** | 1.14M | 1.407 | **1.435** | 0.794 | 0.366 |
| min-asc=2 | 1.13M | 1.432 | 1.464 | 0.791 | 0.362 |

Read: bigger/deeper helps up to d192 L4 (~2.5M); d256 gives nothing more. d≤128 loses ~0.03–0.06.
pool=mean and angle-Film each look like small wins (~0.02–0.03, at the edge of seed noise, need 3-seed confirm — sweep5).
min-asc=2 (≈2× data, noisier labels) no change.

## Sweep 5 — confirmations + H9 MLM pretrain fine-tune (big win)

| tag | n | val MAE | test MAE | test ±1V | exactV |
|---|---|---|---|---|---|
| g_d192_L4 (combo, d192) | 3 | 1.421±0.007 | 1.440±0.002 | 0.795±0.001 | 0.364±0.003 |
| afilm_d128_L4 | 3 | 1.408±0.003 | 1.443±0.007 | 0.792±0.002 | 0.367±0.004 |
| afilm_poolmean_d128_L4 | 2 | 1.398±0.010 | 1.432±0.020 | 0.796±0.000 | 0.366±0.011 |
| afilm_d192_L4 | 1 | 1.420 | 1.448 | 0.794 | 0.364 |
| **ft_mlm_d128_L4** (MLM→fine-tune) | 2 | **1.288±0.004** | **1.311±0.003** | **0.832±0.001** | **0.387±0.002** |
| probe_mlm_d128_L4 (frozen encoder + head) | 1 | 1.855 | 1.872 | 0.694 | 0.292 |

**H9 result: masked-hold pretraining is a large, reproducible win** — test MAE 1.311 vs 1.450 scratch
(Δ≈0.14, ±1V 83.2% vs 79.1%, exactV 38.7% vs 36.3%); two seeds almost identical (1.313, 1.309).
Frozen-encoder linear probe only 1.872 → the pretrained representation isn't linearly readable for grade;
fine-tuning the whole encoder is what unlocks it (so pretraining is a good init / regularizer, not a
"freeze and attach head" feature extractor).
angle-Film (~1.443) and pool=mean (~1.432, 2 seeds) confirmed as small wins; d192 similar to d128 with
these; pretrained fine-tune is still at d128.

## Sweep 6 — soft-target MLM, coord frames, leave-one-angle-out

| tag | n | val MAE | test MAE | test ±1V | exactV |
|---|---|---|---|---|---|
| ft_mlm_d128_L4 (hard CE MLM, 3 seeds) | 3 | 1.286±0.006 | 1.314±0.005 | 0.830±0.003 | 0.386±0.002 |
| **ft_mlmsoft_d128_L4** (distance-kernel MLM, 2 seeds) | 2 | 1.277±0.004 | **1.302±0.006** | 0.834±0.005 | 0.394±0.001 |
| rel_d128_L4 (centroid-relative coords, scratch) | 1 | 1.431 | 1.465 | 0.788 | 0.360 |
| w3d_d128_L4 (3D gravity frame, scratch) | 1 | 1.431 | 1.468 | 0.788 | 0.356 |
| loao40_d128_L4 (train only 40°, test all) | 1 | 1.532 | 3.777 | 0.452 | 0.196 |
| loao40_w3d_d128_L4 | 1 | 1.550 | 3.854 | 0.439 | 0.185 |

- soft (spatial-kernel) MLM beats hard placement CE slightly: 1.302 vs 1.314 (val also lower, exactV 39.4%);
  consistent with the distance-reward intuition but Δ≈0.012 is near seed noise — keep soft version.
- Translation-invariant rel coords and 3D gravity frame: **no in-distribution change** (±0.003) — as
  expected the model already learns y×angle interaction; keep abs for simplicity (rel/3D may still matter
  for cross-board / curved walls, untested).
- Leave-one-angle-out is brutal: train on 40° only → test 30° 3.4, 45° 5.0, 50° 7.0 MAE. The model cannot
  extrapolate the angle→grade relation it never saw (40° stays 1.55). Not a geometry failure — the label
  shift with angle is large (30°−40° = −1.25, 50°−40° = +1.24). Proper version: predict an
  angle-normalized difficulty or evaluate at the same angle. (LOAO raw is not a usable generalization test.)
- `ft_mlm_afp` first attempt crashed (pool=mean changes head shape; pretrain loader now skips mismatched keys
  and re-inits heads) — rerun in sweep7.

## Sweep 7 — pretraining variants, d192, long-training control

| tag | n | val MAE | test MAE | test ±1V | exactV |
|---|---|---|---|---|---|
| ft_mlmsoft_d128_L4 (3 seeds) | 3 | 1.275±0.004 | **1.303±0.004** | **0.834±0.004** | **0.393±0.002** |
| ft_mlm_d128_L4 (3 seeds) | 3 | 1.286±0.005 | 1.314±0.005 | 0.831±0.003 | 0.386±0.002 |
| ft_mlm_afp_d128_L4 (pretrained + angle-Film + pool-mean) | 2 | 1.292±0.006 | 1.316±0.002 | 0.828±0.005 | 0.386±0.001 |
| ft_mlm_d192_L4 (d192 pretrain → fine-tune) | 1 | 1.284 | 1.334 | 0.823 | 0.381 |
| long30_d128_L4 (scratch, 30 epochs) | 1 | 1.397 | 1.436 | 0.795 | 0.370 |

- angle-Film / pool-mean don't stack with pretraining (1.316 vs 1.314) → keep simple cls_mean head.
- d192 pretrain→fine-tune is worse than d128 (1.334 vs 1.314) despite better MLM acc (place 12.4% vs 9.3%);
  likely under-trained/overfit at 12 ep pretrain; best overall stays **d128 L4, soft-MLM pretrain, fine-tune**.
- compute control: 30-epoch scratch only gets 1.436 (val 1.397), far from 1.303 → the MLM gain is not
  just "more epochs"; it's the representation learned from unlabeled climb structure.
- H11 (in sweep8): heteroscedastic Laplace NLL head (μ, b) — test whether distributional head helps.

Current best model: SetEncoder d128 L4 (SwiGLU, AttnRes, emb-norm, QK-norm off) + soft-MLM pretrain
(12 ep, 15% masked, distance-kernel soft placement target σ=6cm, expected-distance 0.5) + 15-ep fine-tune
(SmoothL1 + 0.3 CE(24 bins), w=sqrt(log1p asc)). test MAE 1.303±0.004, ±1id 65.8%, exactV 39.3%, ±1V 83.4%.

## Sweep 8 — heteroscedastic (distributional) head
- `nll_d128_L4` scratch: 1.470, 1.446 (≈ combo scratch, no gain)
- `ft_mlmsoft_nll_d128_L4` (2 seeds): 1.301, 1.305 (≈ plain soft-MLM 1.303, no gain)
- mean predicted Laplace scale b: 1.18 (pretrained) / 1.29 (scratch) grade steps — matches the
  near-duplicate label disagreement (~1.25) → usable uncertainty estimate even though MAE unchanged.

## Final state
- Best: soft-MLM pretrain (d128 L4, 12 ep) → fine-tune (d128 L4 combo, 15 ep), 3 seeds:
  test MAE 1.303±0.004, ±1id 65.8%, exactV 39.3%, ±1V 83.4%, 1.13M params, ~100 s train.
- Full report: `REPORT.md`. Reproduction commands there.
- Not done yet / open: hold-type visual embeddings, Kilter→Tension cross-board, grade-conditioned MLM /
  co-training, synthetic curved-wall pretraining, ordinal CDF / neighbor-soft distribution targets.


## Cross-board: Kilter → Tension layout 9 (`build_cross.py`, `cross_eval.py`, `cross_sweep.sh`)

Tension setup: snapshot tension/9 (72,868 climbs) + Aurora Tension DB (303 placements, layout 9; roles 1–4
mapped by name; 4 sets -> hand/foot 0/1; angles differ: 40/30/20/45/35°). Cleaned 67,958 climbs; usable
26,691 rows (train 21,416 / val 2,699 / test 2,576), same 1–39 grade scale, label mean 17.5±4.2.

| setting | Tension test MAE | exactV | ±1V |
|---|---|---|---|
| mean predictor | 3.485 | — | — |
| zero-shot Kilter model, pid=zero (all hold ids unknown) | 3.045 | 0.196 | 0.505 |
| zero-shot Kilter model, pid=mean Kilter emb | 3.145 | 0.182 | 0.482 |
| Tension from scratch (2 seeds) | 1.509 (1.487/1.531) | 0.390 | 0.799 |
| + Kilter soft-MLM pretrain init (2 seeds) | 1.415 (1.419/1.411) | 0.389 | 0.823 |
| + Kilter supervised final init (1 seed) | **1.342** | 0.409 | 0.842 |

- Zero-shot (no Tension labels) barely beats mean predictor: different hold identities + layout → the
  Kilter model does not transfer as-is.
- Pretrained init helps: scratch 1.509 → MLM-encoder 1.415 (−0.09) → Kilter-supervised 1.342 (−0.17).
  Caveat: Tension has only 21k train rows (vs 69k Kilter); salt with seed replicates before over-reading.
- few-shot 5% runs were invalid: at 5% of rows with fixed 15 epochs there are only ~45 optimizer steps
  (val MAE ~9–12). **Step-matched 10% few-shot** (batch 64, 19 ep = 646 steps vs 630 full): scratch 1.853,
  +Kilter-MLM init 1.667, +Kilter-supervised init **1.649** (exactV 0.321→0.367→0.368, ±1V 0.733→0.755→0.756)
  → the init gain is largest in the low-data regime (Δ≈−0.20 MAE).
- Extra seeds: Kilter-supervised init 3 seeds **1.373±0.030** (1.342 / 1.402 / 1.375), scratch 1.509 (2 seeds),
  Kilter-MLM init 1.415 (2 seeds).


## Data refresh: 2026-12-15 Boardsesh snapshot (schema 16, v1-gzip manifest)

New snapshot: `https://snapshots.boardsesh.com/board-snapshots/v1-gzip/manifest.json` → `kilter/1` built
2026-12-15, 396,541 climbs / 387,947 stat rows (raw download 220.5 MB SQLite; note URL serves raw SQLite
despite gzip manifest — content already decompressed by the mirror). `KILTER_SNAPSHOT` / `KILTER_OUT` env
vars added to `build_dataset.py`, `featurize.py`, `pretrain.py`; built into `data/processed_v2/`.
- Cleaned: **308,976 climbs** (3.96M tokens), 364,614 samples, **94,987 usable** (train 76,161 / val 9,270 / test 9,556; +12,186 climbs, +8,446 usable vs Oct snapshot), 59,239 usable climbs.
- Same recipe retrained (soft-MLM d128L4 12 ep on v2 → 15-ep fine-tune, 3 seeds):
  val 1.2657±0.002, **test MAE 1.307±0.001** (1.3079 / 1.3059 / 1.3071), exactV 40.1%, ±1V 83.4%.
  v1 was 1.303±0.004 → **no measurable change**: +10% data does not move MAE (labels are noise-limited).
- Artifacts: `ckpt/mlm_soft_v2.pt`, `ckpt/final_v2_s0.pt`, `results/preds_v2_s0.npz`, `results/json/v2_final_*.json`.


## Hold-type / visual embedding — feasibility check
- `boardlib images tension data/cross/tension_old.db data/cross/tension_images` works: 38 RGBA PNGs in
  `product_sizes_layouts_sets/` (board layer renders, 1080 px wide; ~11 px/inch → a 15–25 cm hold ≈ 65–110 px).
  Table `product_sizes_layouts_sets.image_filename` maps (product_size, layout, set) → image; placements
  carry (hole x/y, set) so cropping a patch per placement is feasible → small CNN/ViT or hand features
  (area from alpha, aspect ratio, brightness/edge density) as a cross-board hold-type embedding.
- Kilter: `boardlib images kilter` is dead since 2026-03 and the legacy DB has no hold→product metadata, so
  Kilter-side hold photos would need settercloset product scraping / manual mapping. Tension is the better
  testbed for this idea; kept as future work.

## Grade-conditioned masked-hold pretraining ("feed difficulty into pretraining")
`pretrain.py --grade-cond`: labeled train+val climbs get a grade-bin embedding (25 bins, 24 = unknown) as an
extra global-token input during pretraining; unlabeled climbs use the unknown token; at fine-tune the model
uses unknown (24). On v2 data: pretrain place_acc 7.6% (vs 8.5% unconditional), fine-tune test MAE
**1.304±0.005** (1.2991 / 1.3093), exactV 40.2%, ±1V 83.3% vs unconditional 1.307±0.001 / 40.1% / 83.4%
→ within seed noise, no gain. Negative result for this variant.

## Ratings: a mean, not a distribution — and a KL (soft-target) test
- Kilter shared stats are point values: `difficulty_average` (mean of community votes on the 1–39 ladder,
  per climb×angle), `display_difficulty`, `ascensionist_count`; no vote histogram in the snapshot.
  (`quality_average` is a separate star rating mean.)
- Boardsesh publishes a *grades sibling* artifact (`...-grades.db`, 371,722 rows, downloaded to
  `data/new_kilter1_grades.db`): `local_grade`, `universal_grade` (= local−1), `grade_low`, `grade_high`
  (uncertainty interval; e.g. asc=10 → ±~2.2 ids, asc=0 → ±~3.5), `confidence`
  (provisional / setter_only / ...), `ascensionist_count`. That is an interval, not a PMF.
- KL loss for a distribution target: `KL(q‖p) = CE(q,p) − H(q)`, so with a point target it reduces to the
  CE we already use. Tested an approximate q: Gaussian-soft target over the 24 grade bins centred on
  `difficulty_average`, σ=1.2 ids (`train.py --ce-target-sigma 1.2`, v2 data, 2 seeds):
  test MAE **1.310±0.003** (1.3120 / 1.3081) vs hard CE **1.307±0.001** → **no gain** (val identical).
- Distribution outputs tried: heteroscedastic Laplace NLL head (μ, b) — MAE unchanged, learned b≈1.18
  matches the twin-label noise; 24-bin CE head already gives a predictive distribution (used for ±1 V bands).
  A true vote-distribution target would need per-user ascent grades (not in shared snapshots).

## Role semantics and role-label ablations (generalisation to ordinary walls)
Kilter/Tension roles: `start` / `middle` (hand) / `finish` / `foot` — 'foot' is really **foot-only**
(cannot be a hand hold); start/middle/finish are hand-usable. Ordinary gym walls usually have no hand/foot
distinction (all holds hand+foot), only tape for the start (1–2 holds or a start zone) and a top/finish
(maybe none). Tested on v2 (seed 0, baseline full roles 1.3079):
- no_foot_role (foot-only → hand-usable; keep start/finish): **1.3457** (+0.038)
- no_startfinish (keep foot-only): **1.3198** (+0.012)
- no_roles (all tokens hand, no start/finish): **1.3570** (+0.049)
- heuristic (2 lowest holds = start, highest hold = finish, no foot-only): **1.3622** (+0.054)
→ role information is worth only ~0.04–0.05 MAE (4%): making it optional is cheap. Plan: replace the 4-way
role embedding with three independent binary signals (`is_start`, `is_finish`, `is_foot_only`) with an
`unknown`/masked state; recompute nearest-hand/foot distances from `hand_usable` / `foot_usable` sets;
train with role-dropout augmentation (p~0.3–0.5 replace roles by ordinary-wall semantics) so one model
handles fully-labelled boards and unlabelled gym walls. Code hook: `--role-mode` in dataset.py/train.py.

## Mirror augmentation / board symmetry test (corrected)
Not used anywhere in training (legacy DB `holes.mirrored_hole_id` = 0 for layout 1; no mirrored Kilter layout).
- Geometry: layout-1 holes sit on a **staggered (brick-pattern) grid**, so there is **no left-right mirror
  symmetry**: x → 144 − x matches only 512/692 placements (dense rows are symmetric about x=72, sparse rows
  alternate centres 76/68). The board core (rows y = 8…136, 571 holes) IS **centrally symmetric** about
  (72, 72): 559/571 matched, the 12 unmatched are the whole row y=132 whose partner row y=12 is absent
  (559/559 after excluding it). Extra rows y=4 (kickboard) and y=144…176 (larger-height sizes) are outside.
- Model, left-right flip (x' = W − x, same roles — not a board symmetry): MAE **1.5844** vs 1.3079, TTA 1.3663.
- Model, central inversion (x,y)→(144−x,144−y) + swap start↔finish, scaled coords/features transformed
  consistently: MAE **2.5614** (core subset n=591: 1.4536 → 3.7640) → not a difficulty symmetry either
  (holds on opposite sides are different shapes; move directions/foot flags don't match).
  Conclusion: mirror / 180°-rot augmentation is not usable for Kilter layout 1; only worth revisiting for
  layouts that are true mirror layouts (Tension TB2 layout 10).

## Multi-board joint training: mix Kilter + Tension (`mix_train.py`)
Kilter v2 train (76,161 rows) + Tension train (21,416 rows) = 97,577 samples, shared encoder/head; boards
get disjoint hold embeddings (Tension pid +692 → n_placements=995) and offset set ids (+2 → n_sets=4, so set
embedding acts as an implicit board signal). 15 ep, d128×4, batch 512, lr 5e-4, early stop on combined val MAE.
- `mix_kt_mlminit` (init from Kilter soft-MLM v2): **Kilter test 1.3117** (exactV 39.8%, ±1V 83.1%) /
  **Tension test 1.3082** (exactV 42.1%, ±1V 83.9%)   ← Tension at Kilter-level accuracy!
- `mix_kt_scratch` (from scratch): Kilter 1.4111 / Tension 1.4367 (vs Kilter-only scratch ~1.45, Tension-only scratch 1.509).
Reference single-board: Kilter final 1.3079; Tension scratch 1.509, Kilter MLM-init 1.415, Kilter
supervised-init 1.373±0.030 (3 seeds); zero-shot 3.04–3.14.
→ Mixing works: big gain for the low-resource board (Tension −0.065 vs best single-board init), negligible
cost on Kilter (+0.004, single seed). Caveats: 1 seed; board identity is implicit via pid/set embeddings
(no explicit board token / per-board bias head yet); hold embeddings stay disjoint so no visual/hold-shape transfer.

## Dataset expansion, mirror augmentation, engineering & todo experiments (2026-12-16)
### MoonBoard 2016 dataset (`build_board.py`, data/cross/moonboard/processed)
- Source: Boardsesh v1-gzip snapshot `moonboard/2` (2026-12-15), hardware from `data/cross/catalog.db`
  (board_holes/placements/sets/grades), pid offset +2000 maps snapshot frame ids to catalog ids.
- MoonBoard grid coords are indices (x 1..11, y 1..18) → inches via ×8.75 / ×8.0 (board ≈ 96×144 in);
  roles 42/43/44 → start/hand/finish (no foot-only); sets all non-foot (set_id 0).
- 98113 raw → 96704 clean climbs, 97938 samples, **usable 38420** (train 30753 / val 3871 / test 3796);
  grades 13–31 (mostly 19=V4), labels 100% integer consensus (median asc 12), angles only 40 (37014) & 25.
### Tension mirror augmentation (true symmetric board: layout 9, is_mirrored=1)
- Verified `mirror_perm.npy`: 303/303 placements paired, involution, x' = 96 − x (centre x=48in), y/role/set
  all preserved. Kilter layout 1 remains non-mirrorable (staggered holes).
- Tension-only seed0 (d128L4, MLM init): baseline test 1.5248; with `--mirror-aug 0.5` → **1.4606** (−0.064).
  Mirror TTA: baseline model orig 1.5237 / mirrored-input 1.5102 / TTA **1.4521**; mirror-trained model
  orig 1.4606 / mirrored 1.4508 / TTA **1.4212** (pred diff 0.88→0.61, corr 0.956→0.978).
### Engineering: CSR token cache (`FastKilterDataset`, `--fast`)
- Per-climb scaled tensors concatenated into flat CSR (`_flat_tf`, `_flat_ids`, `_s_off`); collate is fully
  vectorised (index_select + scatter into dense padded tensors), zero per-sample Python work.
- Kilter v2 train (76161 rows): loader-only epoch **3.42s → 0.19s (18×)**; full fwd+bwd+step epoch
  **8.46s → 6.64s (1.27×)**; init ~1.2s (one-off). Requires coord_mode=abs, role_mode=full, no mirror/
  role-dropout/subset.
### 3-board mix + mirror aug (`mix_train.py --moonboard-dir ... --mirror-aug 0.5`)
Kilter v2 + Tension + MoonBoard-2016 (128330 train rows), MLM init, seed0: **Kilter 1.3026** /
**Tension 1.2583** / **Moon 0.6815** (exactV 40.3 / 43.3 / 63.4%, ±1V 83.3 / 86.1 / 94.1%).
Reference: 2-board mix 1.3117 / 1.3082; Tension single 1.5248 (mirror-aug 1.4606); Moon mean-predict MAE
1.581 (Moon labels are 100% integer & concentrated at 19 → naturally low MAE; caveat 1 seed, V metrics for
Moon use Kilter grade map but tables agree 13–21). Board identity stays implicit via offset pid/set emb.
### Todo 1 — role-optional model via role-dropout (`--role-dropout 0.5`)
Role info transformed to ordinary-wall semantics (all hand-usable, 2 lowest = start, highest = finish) with
p=0.5 during training. Result (seed0): full-role test **1.3119** (baseline 1.3079) and ordinary-wall
(heuristic) eval **1.3563** vs baseline full-role model **2.2258** (catastrophic) and dedicated
heuristic-trained model 1.3622. Robust across role modes: no_foot_role 1.3963, no_startfinish 1.4636,
no_roles 1.5370 (baseline model: 2.00 / 1.78 / 2.18). One model now works for labelled boards & unlabelled
gym walls at negligible in-domain cost.
### Todo 2 — hold visual embedding (Tension): DINOv2 hold patches close the unseen-hold gap
- Asset: Tension `boardlib images tension` has 44 set-layer renders. For layout 9 / product size 1
  (Full Wall, edges 0..96in×0..156in) files `1.png..4.png` (sets 8..11) are 1080×1755 RGBA = 11.25 px/in;
  mapping px=x/96·W, py=(156−y)/156·H hits alpha>0 at **100% of the 303 placement centres**.
- `src/make_tension_patches.py`: composite 4 layers, crop 96×96px (~8.5in) per placement, keep only the
  alpha component connected to the centre (removes neighbour holds), composite over neutral gray.
  `src/dino_hold_feats.py`: DINOv2-small (`facebook/dinov2-small`, transformers, 112×112, CLS 384-d,
  dimension-standardised) → `data/cross/tension/processed/vision_dino.npy` [303,384]. kNN sanity: nearest
  patches are the same hold shape (half-moons cluster with half-moons, etc.).
- **Unseen-hold OOD experiment** (`src/vision_train.py`): hold out 12/303 placements (seed 0) from
  train/val; train on 11,769 seen-climb rows; test split seen 1,385 / OOD 1,191 rows (climbs with ≥1
  unseen hold); unseen pid rows zeroed in `pid_emb` (unknown hold = zero vector); scratch d128×4, 15ep:
  - pid only:     seen **1.7188** / OOD **2.6236** (exactV .247, ±1V .619)
  - pid + vision: seen **1.7145** / OOD **1.7694** (exactV .383, ±1V .750)
  - vision only:  seen **1.6779** / OOD **1.7589** (exactV .368, ±1V .781)
  → visual embedding removes ~0.85 MAE of the unseen-hold penalty (OOD ≈ seen level); vision-only even
  beats pid on seen climbs in this low-data regime.
- Full Tension data (no holdout, 21k train rows): pid 1.4957 vs pid+vision 1.4939 → neutral/tiny gain.
- Model: `SetEncoder(vision_table=...)` adds a 32-d projection of the fixed per-placement feature table to
  every token (`vision_proj(vis_table[pid])`); no dataset/collate change.
- SAM check (facebook/sam-vit-base, point prompt at each placement centre on the full composite, best of 3
  masks by IoU/area): masks agree with the alpha-CC cutouts (mean IoU 0.923, only 0.3% <0.85; both single
  clean holds, `scratch/tension_sam_compare.png`). Vision features from SAM-masked patches slightly worse
  in the unseen-hold OOD test (pid+vis 1.7822 vs 1.7694; vis-only 1.8085 vs 1.7589) → keeping alpha-CC cuts.
- SAM3 (local service `~/projects/sam-local`, port 8089, `Sam3TrackerModel` bf16; .venv was missing → `uv sync`
  restored it & `systemctl --user start sam3.service`): box prompts fail on small screw-on foot holds (mask =
  whole box/background); **point prompts at the placement centre** work: 303/303 valid, predicted IoU mean
  0.924, mask-vs-alpha-CC patch IoU **0.931** (median 0.938, only 3% <0.85), all single clean holds
  (`scratch/tension_sam3_points_compare.png`). DINOv2 on SAM3-point patches, OOD experiment: pid+vis
  1.8259 / seen 1.7109; **vis-only OOD 1.7271 (best; seen 1.6844)** vs alpha-CC 1.7589 / SAM1 1.8085.
  → SAM3 point masks give the best vis-only OOD (within noise of alpha-CC); keep both (`hold_patches96_sam3_pts.npz`,
  `vision_dino_sam3.npy`).
- Kilter still has no hold images (Aurora image source dead since 2026-03) → cross-board Kilter vision
  blocked; TB1→TB2 layouts 10/11 images exist (catalog `board_product_sizes_layouts_sets`) and the same
  patch pipeline applies (next step). Figure: `docs/figures/fig_vision_ood.png`
  (`scripts/make_vision_figure.py`).
### Todo 3 — angle-normalised parametrisation (`--angle-param linear`)
pred = base + slope·(angle−40)/10 (base & slope from the same pooled head). Held-out angle 30° (train/val
without 30°): standard angle-embedding **2.1226** → linear **1.6073** (exactV 25.3→34.8%, ±1V 63.6→76.7%);
in-domain all angles: 1.3146 vs std 1.3079 (+0.007). (Earlier train-on-40°-only 30° MAE was 3.4.)
### Todo 4 — interval-censored distribution target (`--interval-loss`)
Boardsesh grades DB (371722 rows: universal_grade = local−1, grade_low/high; interval covers 84% of labels,
91% after +1 shift to local scale, mean width 5.3 ids). Aux 24-bin loss = KL to soft target (plateau inside
[low+1, high+1], Gaussian tails σ=0.8); coverage among sampled angles high. Test MAE **1.3160** vs 1.3079
(seed0) → no gain (neutral/slightly worse).

## Cross-board vision pipeline complete (2026-12-16)
### Kilter images found (Climbdex mirror) + Kilter patches
- api.kilterboardapp.com is NXDOMAIN; kilterboardapp.com parked. Working mirror: `https://climbdex.com/board-images/kilter/<image_filename>` (31 unique PNGs = all catalog image_filename rows for board_type='kilter'; layout 1 Original 12 files, layout 8 Homewall 12 files; 2 transparent redacted demo PNGs 47/49 unused). Saved `data/cross/kilter_images/`.
- `src/make_kilter_patches.py`: layout 1 placements span multiple product sizes (x -20..164/y up to 176); each placement picks a product size containing it (16x12 for 622, 12x14 58, 8x12 10, 7x10 2); composite sets 1 Bolt Ons + 20 Screw Ons; map via size edges; crop 8.5in → resize 96x96; keep centre-connected alpha component (r≤10 seed).
- Coverage: **641/692 placements (92.6%) have hold pixels**; 51 top-row holds (y=160/168/176, part of 12x14 extension; absent from the 12x14 layer PNG) stay neutral gray → constant DINO feature placeholder (pid still distinguishes them). Kilter holds are monochrome light-grey renders (mean fg lum 178) so vision captures shape only. `data/processed_v2/vision_dino.npy` [692,384]; sheet `scratch/kilter_patch_sheet.png`.
### New board datasets + images + patches + DINOv2 features (subagents)
- Tension TB2: layouts 10 (Mirror) & 11 (Spray), 690 placements each, snapshots 2026-12-16; cleaned climbs 55,557 / 34,246; usable 17,602 (14,135/1,764/1,703) / 13,837 (11,166/1,315/1,356); grades 10-31/10-32; product size 10 edges -92..92×0..144 (TB2 art has centre mounting-hole cutout → exact-centre alpha 84/89%, r≤10 hit 100%); `hold_patches96_clean.npz`, `vision_dino.npy` [690,384].
- decoy (layout 2 Dungeon Trainer; 8,916 clean climbs, usable 3,066 = 2,439/336/291; 458 placements; 46/46 images from api.decoyboardapp.com), grasshopper (layout 1; 22,808 climbs; usable 7,055; 466 placements; 16/16 images), soill (layout 1; 2,276; usable 445; 340 placements; 2/2 images), touchstone (layout 1; 1,353; usable 344; 648 placements; 1/1 image). All pid-offset 0, coordinate scale 1.0 (inches), centre-hit ≥87% exact / 100% ≤4px; DINO features [N,384] all finite. Summaries: results/cross_vision_tension_tb2_summary.json / cross_vision_other_summary.json.
### Unseen-hold OOD sweep (`src/vision_sweep*.sh`; 4% random placements unseen, 15ep except small boards need ≥300 optimizer steps; seed0)
OOD test MAE (pid → pid+vis → vis-only), test seen/OOD n:
- Kilter (28/692 unseen): 1.4570 → 1.4335 → **1.3984** (6,171/3,385)   [seen 1.496/1.495/1.469]
- Tension TB1 (12/303): 2.6236 → 1.7694 → 1.7589 (1,385/1,191) [alpha-CC patches; SAM3 best vis-only 1.7271]
- Tension TB2 Mirror (28/690): 1.7860 → 1.7143 → **1.6720** (1,070/633)
- Tension TB2 Spray (28/690): 1.9480 → 1.7337 → **1.7015** (882/474)
- Decoy (18/458): 1.9813 → 1.6268 → **1.5259** (170/121)
- Grasshopper (19/466): 1.4515 → 1.2094 → **1.2023** (406/280)
- soill (14/340; tiny test 53/22): 1.1710 / 1.6107 / 1.9111 — inconclusive (22 OOD rows, pid best)
- touchstone (26/648; tiny test 19/14): 1.9798 / 2.5653 / 2.2710 — inconclusive (14 OOD rows)
Small-board pitfall: default 15 epochs on ≤1.3k seen-train rows = only 1–45 optimizer steps → MAE 5–13 (underfit); `--min-steps 300` in vision_train.py fixes it. Kilter OOD gain is modest (−0.02..−0.06; OOD baseline already OK because 1/28 unseen hold in a 13-hold climb and zero pid ≈ generic hold), whereas boards with fewer holds / more unique hold art (TB1/Decoy/Grasshopper/TB2) gain 0.10–0.85. Figure: docs/figures/fig_vision_crossboards.png; summary results/cross_vision_ood_summary.json.

## Vision channel added to multi-board mix (2026-12-16, `--vision` in mix_train.py)
8-board mix: Kilter + Tension TB1 + TB2 Mirror/Spray + decoy + grasshopper + soill + touchstone (131,621 train
rows, offsets in placements.csv, vision_table [4287,384] standardized per board, zeros for boards without images;
MLM-init, 15ep, seed 0). Best-val checkpoint test MAE (no-vis → +vision):
Kilter 1.3029→1.4030; Tension TB1 1.3352→1.4382; TB2 Mirror 1.2038→1.2562; TB2 Spray 1.1939→1.2969;
decoy 1.2977→1.4006; grasshopper 1.1486→1.1727; soill 0.9794→1.0549; touchstone 1.5033→1.4873.
→ On standard test splits (all holds seen) adding frozen-DINO vision HURTS most boards (~+0.04–0.10), while the
no-vis 8-board mix itself is strong on small boards via shared encoder/geometry (e.g. decoy single-board scratch
~2.0 → 1.30; grasshopper 1.45 → 1.15). Reading: pid embeddings memorize seen-hold identity (in-domain), vision
is what supplies unseen-hold/cross-board transfer (all OOD boards: vis-only best, see OOD section). Naive
pid+vis fusion lets the model lean on pid and vision doesn't pay rent; next: pid-dropout / vision-only branch
for generalization (or distill pid→vision) and evaluate OOD in the mix setting.

## Follow-ups: pid-dropout, vision in mix with dropout, TB1→TB2 zero-shot (2026-12-16)
### pid-dropout (sample-level: zero pid embedding for whole climb with p=0.5 during training; pid+vis)
Unseen-hold OOD sweep (`src/vision_dropout_sweep.sh`; seen / OOD MAE vs pid+vis baseline and vis-only):
- Kilter: 1.4963 / 1.4373 (pid+vis 1.4947/1.4335; vis 1.4688/1.3984) → no help
- Tension TB1: 1.7097 / 1.7730 (pid+vis 1.7145/1.7694; vis 1.6779/1.7589) → no help
- TB2 Mirror: **1.5554 / 1.5852** (pid+vis 1.6467/1.7143; vis 1.5937/1.6720) → best on both (+0.09/0.13 OOD vs pid+vis)
- TB2 Spray: **1.5826 / 1.6921** (pid+vis 1.6592/1.7337; vis 1.6462/1.7015) → best seen, OOD ≈ vis
- decoy: 1.4251 / 1.6126 (pid+vis 1.5898/1.6268; vis 1.4528/1.5259) → seen best, OOD worse than vis-only
- grasshopper: 1.3225 / 1.1953 (pid+vis 1.3010/1.2094; vis 1.3945/1.2023) → OOD best, seen slightly worse
→ Sample-level pid-dropout helps TB2 layouts (also improves seen) but is not a universal fix; vis-only still
best/equal on most OOD boards. Kept as option (`--sample-pid-dropout` in vision_train.py & mix_train.py).
### 8-board mix with vision + pid-dropout (seen-hold standard test, seed0)
no-vis → +vision → +vision+pid-dropout0.5:
Kilter 1.3029 → 1.4030 → 1.3775; TB1 1.3352 → 1.4382 → 1.3815; TB2M 1.2038 → 1.2562 → 1.2177;
TB2S 1.1939 → 1.2969 → 1.2762; decoy 1.2977 → 1.4006 → **1.2893**; grasshopper 1.1486 → 1.1727 → **1.1189**;
soill 0.9794 → 1.0549 → 1.0272; touchstone 1.5033 → 1.4873 → 1.5851.
→ dropout recovers most vision damage & slightly beats no-vis on decoy/grasshopper, but no-vis remains best
overall in-domain. Vision+pid-dropout belongs to the OOD/generalization model, not the in-domain scorer.
### TB1 → TB2 zero-shot vision-only transfer (`src/eval_vision_cross.py`)
Train vision-only on TB1 full (test 1.5336), evaluate directly on TB2 layouts: TB2 Mirror zero-shot MAE
**5.295** (mean-pred baseline 3.912, n=1703); TB2 Spray **4.846** (baseline 3.854, n=1356) → fails; TB2 hold
art/label scale doesn't transfer from TB1 zero-shot (cross-board needs joint training / board token, as mix does).

### 8-board mix with placement holdout (`--ood-holdout 0.04`, 22ep, seed0; seen → OOD test MAE)
No-vis baseline → +vision +pid-dropout0.5:
- Kilter: 1.3588 → 1.4507 | OOD 1.3586 → 1.3650
- Tension TB1: 1.3777 → 1.4654 | OOD 1.4698 → **1.4032**
- TB2 Mirror: 1.3144 → 1.2808 | OOD 1.3297 → 1.3800
- TB2 Spray: 1.3525 → 1.2843 | OOD 1.5294 → **1.3553**
- decoy: 1.3486 → 1.3165 | OOD 1.5748 → 1.6729
- grasshopper: 1.1684 → 1.1557 | OOD 1.3104 → **1.2369**
- soill: 0.9304 → 1.0484 | OOD 1.0345 → 1.3471
- touchstone: 2.1142 → 1.9050 | OOD 2.0200 → **1.6317**
Pooled OOD (weighted by n): 1.390 → **1.371** (−0.019), driven by TB2 Spray/TB1/grasshopper; hurts seen on
Kilter/Tension (largest boards) and decoy OOD. Verdict: pid-dropout+vision in mix is a small/net-mixed OOD gain,
not a free lunch; seed0 only. Keep no-vis mix as in-domain flagship; if OOD matters, train a separate
vision+pid-dropout variant.

## 8-board mix confirmation: 3 seeds, +MoonBoard, role-dropout (2026-12-16)
No-vis 8-board mix (Kilter + TB1 + TB2M + TB2S + decoy + grasshopper + soill + touchstone), test MAE seeds
0/1/2 → mean±std:
- Kilter 1.3029/1.3080/1.2988 → **1.3032 ± 0.0046** (beats single-board 1.3079)
- Tension TB1 1.3352/1.3303/1.3176 → 1.3277 ± 0.0091
- TB2 Mirror 1.2038/1.1727/1.2131 → 1.1965 ± 0.0210
- TB2 Spray 1.1939/1.2146/1.2147 → 1.2077 ± 0.0120
- decoy 1.2977/1.1793/1.2416 → 1.2395 ± 0.0597
- grasshopper 1.1486/1.0821/1.1137 → 1.1148 ± 0.0334
- soill 0.9794/1.2560/1.2337 → 1.1564 ± 0.1538 (446 usable only)
- touchstone 1.5033/1.4830/1.3822 → 1.4562 ± 0.0644
- Final checkpoint was best-val at ep 15/11/15 — no sign of under-training.
9-board (+MoonBoard 2016) seed0: Kilter 1.3155, TB1 1.3244, TB2M 1.2006, TB2S 1.1833, decoy 1.3287,
grasshopper 1.1236, soill 1.0154, touchstone 1.4471, **Moon 0.6694** (vs 2-board mix 0.6815) → adding Moon
costs nothing measurable & gets Moon-level accuracy.
Role-dropout 0.5 in 8-board no-vis mix seed0: Kilter 1.3120, TB1 **1.3192**, TB2M 1.2015, TB2S 1.2291,
decoy 1.2864, grasshopper 1.1441, soill 0.9863, touchstone 1.5288 → in-domain unchanged within noise;
gives the ordinary-wall role robustness from the single-board test for free (could be default for mix).

## Community grade drift over time (Oct 3 → Dec 15, 2026 snapshots; `src/grade_drift.py`)
Kilter shared (uuid,angle) rows n=365,034 with both difficulty_average:
- 93.34% exactly unchanged; |Δ|>0.01 5.9%, >0.1 3.1%, >0.5 0.95%, >1 0.38%, >2 0.15%; mean signed Δ +0.0011 id
  (no global inflation/deflation); direction up 3.1% / down 3.6% / same 93.3%; rounded grade changed 1.41%
  (of changed: 45.7% up / 54.3% down). Mean |Δ| 0.024 id.
- Drift is vote-driven: rows with δasc>0 = 14.4% (mean δasc 2.95); among δasc 0.5-2.5: 37.5% changed (mean|Δ|
  0.165); δasc 2.5-10: 59% changed (0.156). Rows with no new votes: only 0.2% changed. High-vote rows stable:
  asc≥100 mean|Δ| 0.011 despite 44% receiving updates (vs asc 5-10: 0.033).
- By grade: low grades drift up slightly (10: +0.047, 12: +0.014, 14: +0.007), high grades drift down slightly
  (26: −0.015, 28: −0.023, 30: −0.059, 32: −0.117; few rows) → mean reversion / noise averaging, not inflation.
  By angle: similar magnitudes (~0.02-0.03 id) except low-sample 0°/5° (0.05-0.065).
- quality_average also drifts: 9.7% changed, mean Δq +0.018.
- Tension layout 9 (Oct→Dec): 90.5% unchanged, |Δ|>0.5 0.23%, rounded grade changed 0.52%, mean Δ +0.0004,
  rows with new votes 10.9% → same picture (even more stable).
- Web: kilterboard.io/support explicitly says grade = current weighted-average consensus and can change as people
  vote; no periodic re-grade / scale change observed. Implication: labels are slightly non-stationary across
  snapshots (53.9k Kilter rows changed between our two snapshots) — fine for refreshed retrain (1.303→1.307), and
  argues against mixing snapshots in one train/test split without time awareness.

### Label-drift effect on v2 test predictions (`preds_v2_s0.npz` vs Oct snapshot)
Of 9,556 v2 test rows, 9,039 have an Oct-snapshot label: 42.2% exactly unchanged, 19.3% |Δ|>0.01,
3.5% |Δ|>0.25, 1.5% |Δ|>0.5, mean|Δ| 0.044 id. MAE against Dec label 1.3007 vs Oct label 1.3166.
On drifted rows (|Δ|>0.5, n=138): MAE_new 2.089 vs MAE_old 2.800 → the model tracks the refreshed labels,
while drifted rows are themselves noisier (MAE 1.29 stable vs 1.32 changed>0.01). corr(|err|,|drift|)=0.065.
→ ~1.5% of test rows carry >0.5-id label churn; snapshot refresh (Dec) matters slightly and drift rows are a
small irreducible error source (~consistent with seed noise ±0.004 overall).

## Temporal split experiment (train on pre-2025 climbs, test on 2025+; `src/make_time_split.py`)
Using published_at (usable rows 24.3% have published_at NaN — excluded; train 59,265 rows/31,141 climbs,
val 6,532, test 6,212 rows/5,094 climbs from 2025-2026):
- Test set is harder/noisier than random split: label mean 19.80 vs train 19.21; asc median 7 vs 13 (mean 14 vs
  252); mean-pred MAE 4.386 vs 3.699 on random split. MLM-init same recipe: val (old) 1.2445, **temporal test
  MAE 1.4568** (exactV 35.6%, ±1V 77.7%); scratch: val 1.3855, temporal test **1.6489** (random-split same
  recipes: 1.3079 / ~1.45). So temporal test is +0.15 MAE harder than random-split test, with most of the gap
  plausibly test composition (new climbs have ~half the votes & different grade mix) rather than grade-standard
  drift (which we measured at ~1.5% rows >0.5 id churn). Caveat: MLM pretraining saw all climbs unlabeled
  (transductive); a strict temporal pre-train would need rebuilding MLM on pre-2025 climbs only.

## Leave-one-board-out zero-shot test (`src/eval_unseen_board.py`, 2026-12-16)
Train 7-board no-vis mix excluding grasshopper (seed0, 15ep; checkpoint `ckpt/mix_loo_no_grasshopper_s0.pt`,
NP=3821, NS=14; internal boards Kilter 1.3020, TB1 1.2742, TB2M 1.1908, TB2S 1.1642, decoy 1.2146,
soill 1.2477, touchstone 1.3848). Evaluate on grasshopper test (n=686) by adding an untrained unknown placement
row and unknown set row:
- unknown=zero: MAE **3.0657** vs mean-pred baseline 3.1005 (in-8-board-mix grasshopper = 1.11) → no real gain.
- unknown=mean: MAE **4.2010** (worse than mean baseline).
Conclusion: a board not seen during training cannot be zero-shot graded from geometry/roles alone; hold identity
(pid) + board conditioning carry the signal. Practical route for new board remains labels → fine-tune / mix
(earlier Tension few-shot/fine-tune numbers).

## Leave-one-board-out few-shot curve (`src/fewshot_unseen_board.py`)
Start from the 7-board mix checkpoint (no grasshopper), add 466 new pid rows + 2 new set rows (rand init),
fine-tune full model 200 steps (batch 64, lr 1e-3 cosine) on a fraction of grasshopper train climbs (val early-
stop every 50 steps), test on grasshopper test (n=686). Mean-pred baseline 3.1005, zero-shot 3.0657.
- 1% climbs (30 climbs / 64 rows): **2.1015** (exactV 0.322, ±1V 0.671)
- 3% (89 / 163): **1.9211**
- 5% (149 / 320): **1.7182**
- 10% (297 / 587): **1.4445**
- 25% (743 / 1492): **1.3117** (exactV 0.434, ±1V 0.848)
- reference: grasshopper in the full 8-board mix (100%, 5,702 rows, joint training) = 1.11
→ A few hundred labelled samples (~5-10% of a small board) already recover most of the gap; new-board onboarding
is practical via fine-tune/mix, zero-shot is not.

## Strict temporal MLM pretraining (close transductive caveat)
Rebuilt MLM pretraining view restricted to climbs published <2025 (`src/make_time_mlm_dir.py`,
147,858 climbs kept; 161,118 excluded), same recipe (`--soft`, 12 ep, 236s, ckpt `ckpt/mlm_soft_v2_time.pt`,
place_acc 0.054 vs 0.085 on all-climb MLM), then fine-tuned on the temporal split (`processed_v2_time`):
- val (old climbs) **1.2795**, temporal test (2025+) **MAE 1.4976** (exactV 34.8%, ±1V 77.1%)
- vs transductive MLM (saw future climbs unlabeled): test 1.4568 → strict is +0.041 worse (small but real
  amount of benefit comes from seeing future geometry); still far better than scratch 1.6489.
Conclusion: temporal extrapolation gap (~1.50 vs random-split 1.31) is not an artifact of MLM leakage; it is
mainly newer/less-voted test composition + limited old→new shift.

## Uncertainty calibration: Laplace NLL head + Boardsesh intervals (2026-12-16)
Model `ckpt/final_v2_nll_s0.pt` (`--nll`, v2 data, MLM init): val 1.2709 / **test 1.3044** (vs 1.3079 baseline —
NLL head doesn't hurt); learned scale b mean 1.22 (median 1.21). Code `src/calibration.py`,
figure `docs/figures/fig_calibration.png`, JSON `results/calibration_v2_nll.json`.
- Laplace coverage (test n=9,556): nominal 50/63.2/80/86.5/90/95% → empirical **41.9/57.1/78.0/87.2/91.6/96.8%**
  → good 80–95% coverage (slightly conservative tails) but central intervals too narrow (sharper peak/heavier tails
  than Laplace). Global rescale alpha*=1.06 only changes NLL 1.2530→1.2512; after: ±b 0.596, ±2b 0.891, ±3b 0.975.
- Uncertainty signal is weak: corr(b, |err|)=0.203; corr(b, asc)=0.002. Error strongly depends on vote count
  (MAE by asc: 5–10 1.453, 10–25 1.254, 25–100 1.157, 100+ 1.130) but mean b barely moves
  (1.241/1.222/1.196/1.203) — model input does not include ascensionist_count, so b captures geometry difficulty
  noise but not label reliability. Adding log(asc+1) as input / quantile head or conformal on asc buckets is the
  obvious next lever.
- Boardsesh interval [grade_low, grade_high] (width mean 2.78): covers difficulty_average only **63.9%**;
  model pred inside interval 50.1%; MAE(midpoint, y)=1.071; corr(width, |err|)=0.143; corr(width, b)=0.005.
  Model ±1.645b covers y 78.9% vs interval 63.9% → community interval is narrower than model's 80% range and not
  a confidence interval for the average; model b and community width are nearly independent.

## Ascensionist-count feature + uncertainty calibration follow-up
Added per-sample `--asc-feat` to dataset/model/train: append log1p(asc)/5 as 7th cfeat column (KilterDataset &
FastKilterDataset), SetEncoder `cfeat_dim=7`, pretrained glob_proj expanded with a zero column inserted at the
cfeat/angle boundary so old weights load cleanly. Train NLL model (`ckpt/final_v2_nll_asc_s0.pt`, same recipe):
- val 1.2674 / **test 1.3029** vs no-asc NLL 1.3044 (tiny gain, within noise); b mean 1.176 (was 1.223).
- b now moves slightly with vote count: test bucket b 1.197 (asc5–10) → 1.173 → 1.148 → **1.152** (100+), vs
  no-asc 1.241→1.203; corr(b, asc) = −0.014 (val −0.063; still weak). MAE by asc unchanged (1.459/1.252/1.155/1.103).
- Coverage (test): nominal 50/63.2/80/86.5/90/95% → **40.7/55.4/76.9/85.3/89.8/96.0%** (vs 41.9/57.1/78.0/87.2/
  91.6/96.8 without asc) — center still undercovered; NLL raw 1.2562 (worse) vs 1.2530; α*=1.10 gives 1.2512.
→ asc feature helps MAE a hair & makes scale vote-aware, but Laplace family cannot fix the peaked-center/tail
shape; next uncertainty lever is a mixture/two-piece quantile head or conformal intervals per asc bucket.

## Split conformal calibration (NLL+asc model; val → test; `src/conformal_calib.py`)
Using val (n=9,270) as calibration set, test (n=9,556) evaluation; central coverage at nominal 50/80/90/95%:
- Laplace b (model's own): 40.7 / 76.9 / 89.9 / 96.0%; 90% width 5.42
- global symmetric conformal: **49.1 / 78.2 / 89.1 / 94.5%**; 90% width **5.31**
- per-asc-bucket symmetric conformal: 49.3 / 78.2 / 88.9 / 94.8%; width 5.28
- per-asc-bucket asymmetric CQR: 48.5 / 78.1 / 88.9 / 94.6%; width 5.27
- 90% coverage by asc bucket: Laplace b 0.871 (5–10) → 0.901 → 0.930 → 0.941 (100+), bucket conformal
  0.884 / 0.890 / 0.895 / 0.897.
→ Split conformal on val fixes the Laplace center undercoverage (40.7→49.1 at 50%) and is slightly narrower at
90% (5.31 vs 5.42); per-bucket conformal barely changes overall but equalizes coverage across vote-count buckets
(Laplace over-covers high-vote climbs, under-covers low-vote ones). Recommendation: report conformal intervals
(global or bucket) rather than raw Laplace b. JSON `results/conformal_calib.json`.

## Unseen-board zero-shot with vision features (LOO vision+pid-dropout model)
Train 7-board mix without grasshopper using `--vision --sample-pid-dropout 0.5` (seed0, 15ep; in-domain boards
degrade as expected: Kilter 1.3994, TB1 1.4005, TB2M 1.2662, TB2S 1.2628, decoy 1.2558, soill 1.0627,
touchstone 1.3478). Extend model with 466 new pid rows (zero/mean init), 2 new set rows, and append normalized
grasshopper `vision_dino.npy` rows to the vision table; eval grasshopper test (n=686):
- vis + zero rows: MAE **4.0750**; vis + mean rows: 3.9947
- same model with vision zeroed / unknown rows: 4.0395 / 4.0739
- reference: no-vision 7-board LOO model zero-shot 3.0657; mean baseline 3.1005.
→ Even with hold images, an unseen board zero-shot is not usable (and the vision+pid-dropout model is worse than
the no-vis LOO model; it leans on vision only partially and has pid-conditioned projections). Confirms: need
labels (few-shot works: 1.44 at 10%) to onboard a new board.

## Vision-only mix: no pid embeddings / no board token -> unseen-board zero-shot works (2026-12-16)
`mix_train.py --vision --vision-only` (7 boards excluding grasshopper: Kilter, TB1, TB2M, TB2S, decoy, soill,
touchstone; geometry + DINOv2 hold patches + one shared set embedding; no pid_emb, seed0, 15ep,
`ckpt/mix_loo_nog_visonly_s0.pt`; params 1.12M):
- In-domain test MAE: **Kilter 1.2830** (exactV 0.408, ±1V 0.839), TB1 1.2570, TB2M 1.1064, TB2S 1.1515,
  decoy 1.1035, soill 1.1917, touchstone 1.2462 — **better than the no-vis pid flagship mix** (Kilter
  1.3032±0.0046)! Removing pid/board memorization + using vision helps generalization even in-domain.
- Zero-shot grasshopper (held-out board) with vision_table extended by grasshopper's normalized DINOv2 rows:
  MAE **2.1269** (exactV 0.277, ±1V 0.628) vs mean baseline 3.1005 — vs pid-mix LOO zero-shot 3.0657 and
  vis+pid0.5 LOO zero-shot 4.0750. First working unseen-board zero-shot!
- Caveats: still needs the new board's hold images (image feature normalization uses its own stats, no labels);
  we still need to test a couple of boards as LOO target and run architecture experiments (proj head, DINO
  variant/layers, resolution, mask shape/size features, grip-type classifier features).
Code: `mix_train.py --vision-only`, `eval_unseen_vision.py --no-ids`.

## Absolute hold size from patches (`src/hold_size_features.py`, `hold_size_feats.npy`)
No size metadata in catalog (hole names are grid coordinates like `35,KB1` / `C,12`), but patches have known
physical crop: Kilter 8.5in (resized), TB1 8.53in, TB2 12.09in, decoy 7.82in, grasshopper 12.09in, soill
8.53in, touchstone 12.80in. Silhouette mask = clean patch RGB differs from gray 115; per-placement
[area_in2, eq_diam_in, bbox_w, bbox_h, border_frac, fg_frac]. Median equivalent diameter: Kilter 4.68in
(p10 2.37, p90 5.65; 51 empty patches), TB1 3.98, TB2M 3.82, TB2S 3.84, decoy 2.59, grasshopper 3.50,
soill 3.17, touchstone 4.49 (49% clipped at patch border -> underestimate). Summary
`results/hold_size_summary.json`. Good candidate extra token features for vis-only architecture experiments.

## Vision-only architecture experiments: hold-size features first pass (mixed) + patch-mean DINO ready
Hold-size feature validation: per-sample mean equivalent diameter correlates with difficulty (Kilter r=-0.276,
grasshopper r=-0.155 — bigger holds easier), so signal is real. Three integration attempts on 7-board vis-only LOO:
1) raw concat into token input, per-board standardized: Kilter 1.3604, TB1 1.3679, TB2M 1.2329, TB2S 1.2601,
   decoy 1.2981, soill 1.0942, touchstone 1.2832; zero-shot grasshopper 2.7660 (vs baseline 2.1269).
2) same but fixed absolute scale (no per-board normalization): Kilter 1.3624, TB1 1.3595, TB2M 1.2423,
   TB2S 1.1994, decoy 1.1933, soill 1.1769, touchstone 1.3593.
3) residual projection `x += hold_proj(hold_feats)` after tok_proj (does not dilute emb_norm): Kilter 1.2839
   (≈baseline 1.2830), TB1 1.2734, TB2M 1.1308, TB2S 1.1788, decoy 1.1106, soill 0.9726 (better), touchstone
   1.4704 (worse), zero-shot grasshopper 2.5169 (vs 2.1269).
→ naive engineered size features add noise/overfit and hurt zero-shot; likely DINO patch scale already encodes
relative size, and mask clipping (touchstone 49%, TB2 13%) corrupts absolute estimates. Keep in todo: clean masks
(avoid clipped borders / use alpha masks), try size-only scalar gate, mask-aware DINO pooling, and hold-type
embeddings. Also generated DINOv2 patch-token-mean features (`vision_dino_patchmean.npy` all boards,
`src/dino_patchmean_feats.py`) and added `--vision-file` switch for the next architecture runs.

## Vision-only architecture sweep + scale FiLM (2026-12-16)
Baseline vis-only (CLS, proj32): in-domain Kilter 1.2830, zero-shot grasshopper 2.1269 (exactV .277, ±1V .628).
- DINO **patch-token mean** (`vision_dino_patchmean.npy`): Kilter 1.2853, TB1 1.2633, TB2M 1.1259, TB2S 1.1335,
  decoy 1.1034, soill 1.1561, touchstone 1.3029; zero-shot **2.8950** (worse than CLS).
- **vis-proj-dim 64** (single wider linear projection): Kilter 1.3673, TB1 1.3998, TB2M 1.2269, TB2S 1.2216,
  decoy 1.2702, soill 1.0929, touchstone 1.6510; zero-shot **3.1479** (worse; wider fresh proj overfits/less stable).
- **Scale FiLM** (`--hold-scalar --hold-film`; 3-d scale features [log eq diameter (fixed norm), border_frac,
  empty] → MLP γ,β; zero-init, applied to token embeddings `x*(1+γ)+β`): Kilter 1.2867, TB1 1.2614, TB2M 1.1167,
  TB2S 1.1798, decoy 1.1753, soill 1.2304, touchstone 1.2715; zero-shot **2.0687** (exactV .270, ±1V .671)
  → best zero-shot so far (+0.058 MAE, ±1V +4.3pt), in-domain ~0.01–0.07 worse than baseline.
Diagnostic: DINO CLS features linearly encode log(equivalent diameter) almost perfectly (5-fold CV R²: Kilter
0.972, grasshopper 0.975, Tension 0.993) — so frozen DINO already knows size; the issue is conditioning/usage,
and scale FiLM is the first integration that improves unseen-board zero-shot. Next: surface-distance geometry
(dist − r_i − r_j) / radius in tf, mask-aware pooling, and LoRA/adapters on DINO.

## Scale FiLM + surface-distance geometry (2026-12-16)
`--geom-radius`: replace center-to-center neighbour distances with surface distances `max(center_dist - r_i - r_j, 0.01)`
using mask-derived equivalent radii (cached per climb in KilterDataset). Combined with `--hold-scalar --hold-film`:
- In-domain: **Kilter 1.2792** (baseline 1.2830, film-only 1.2867; new best), TB1 1.2502 (best), TB2M 1.1041,
  TB2S 1.1513, decoy 1.1406, soill 1.1468, touchstone 1.2536.
- Zero-shot grasshopper: **2.2168** (exactV .264, ±1V .637) — worse than film-only 2.0687 (and baseline 2.1269);
  radius estimates are board-noisy (clipped masks) so surface geometry shifts cross-board.
→ Keep `--hold-scalar --hold-film` as best unseen-board zero-shot config; surface geometry useful in-domain
(Kilter best) but not for cross-board until masks cleaned. Next: mask-aware DINO pooling, tight-crop + size token,
or LoRA visual adapter.

## Mask-aware DINO pooling (8x8 patch tokens weighted by silhouette; 2026-12-16)
`src/dino_mask_feats.py` → `vision_dino_maskmean.npy` all boards (8x8 DINO patch tokens pooled with the
silhouette mask; empty masks fallback to uniform; 51 Kilter patches).
- Plain maskmean (no FiLM): in-domain Kilter 1.2890, TB1 1.2772, TB2M 1.1148, TB2S **1.1218**, decoy 1.1399,
  soill 1.1859, touchstone 1.2931; zero-shot grasshopper **2.0520** (exactV .265, ±1V .675) — new best zero-shot
  (vs CLS 2.1269, CLS+FiLM 2.0687).
- maskmean + scale FiLM: Kilter 1.2824, TB1 1.2578, TB2M **1.1005**, TB2S 1.1501, decoy 1.1555, soill 1.3531,
  touchstone **1.2321**; zero-shot 2.2031 (worse than maskmean plain).
→ Mask-aware pooling is the best zero-shot config so far; FiLM helps CLS (2.13→2.07) but hurts with maskmean.
Takeaways: pooling mask matters for cross-board reuse; keep CLS/maskmean/scale-conditioning variants documented.
Next: multi-LOO confirmation, tight-crop shape + explicit size token, LoRA/fine-tuned DINOv2 adapter.

## Second LOO target board: decoy (7-board vis-only excluding decoy; NP=3829) (2026-12-16)
- maskmean features: in-domain Kilter 1.2827, TB1 1.2736, TB2M 1.0985, TB2S 1.1443, **grasshopper 1.0706**,
  soill 1.2814, touchstone 1.2792; zero-shot decoy test (n=291) **2.8252** vs mean baseline 3.2948.
- CLS features: in-domain Kilter 1.2898, TB1 1.2749, TB2M 1.1186, TB2S 1.1386, grasshopper 1.1015,
  soill 1.2967, touchstone 1.3032; zero-shot decoy **2.7137** vs mean 3.2948.
→ Vision-only beats mean baseline zero-shot on both LOO targets (grasshopper & decoy); maskmean vs CLS ranking
flips by target board (grasshopper maskmean 2.052 < CLS 2.127; decoy CLS 2.714 < maskmean 2.825). Board-to-board
scale/label differences remain; DINOv3 (if accessible) is the next backbone axis.

## Vision-only few-shot curves on LOO boards (`src/fewshot_vis_board.py`, 2026-12-16)
- Grasshopper (maskmean LOO ckpt `mix_loo_nog_visonly_maskmean_s0.pt`): zero-shot 2.052 → 1% climbs (30) 1.526
  → 3% 1.434 → 5% 1.342 → 10% 1.380 → 25% (743 climbs) **1.229** (exactV .456, ±1V .859). Much better than
  pid-model few-shot at same fractions (pid: 1% 2.10, 5% 1.72, 10% 1.44, 25% 1.31).
- Decoy (maskmean LOO ckpt `mix_loo_nodecoy_maskmean_s0.4?` = `mix_loo_nodecoy_maskmean_s0.pt`): zero-shot 2.832
  → 1% (16 climbs/22 rows) 2.657 → 3% 1.908 → 5% 1.949 → 10% 1.635 → 25% (388) **1.389**.
→ New-board onboarding: vision-only zero-shot + tiny fine-tune (no new embeddings) dominates pid-model few-shot;
even 3–5% labels (~50–150 climbs) gets MAE 1.3–1.9 on these small boards.

## DINOv3 ViT-S/16 (non-gated timm mirror) vs DINOv2 (2026-12-16)
Found non-gated weights `timm/vit_small_patch16_dinov3.lvd1689m` (gated=False; official facebook/dinov3-* are
gated manual, no HF token here). `src/dino3_feats.py` maps timm safetensors into transformers DINOv3ViTModel
(strict load 0 missing/unexpected; 21.6M, 384-d, 4 registers, 7x7 patches) and saves cls/patchmean/maskmean.
7-board vis-only LOO excluding grasshopper:
- DINOv3 maskmean: Kilter **1.2694** (new best in-domain), TB1 1.2551, TB2M 1.1132, TB2S 1.1696, decoy **1.0820**,
  soill 1.2280, touchstone 1.4131; zero-shot grasshopper **2.8208** (DINOv2 maskmean 2.0520, CLS 2.1269).
- DINOv3 CLS: Kilter 1.2821, TB1 1.2745, TB2M 1.1088, TB2S 1.1477, decoy 1.1002, soill 1.1659, touchstone 1.5176;
  zero-shot **2.5889** (DINOv2 CLS 2.1269).
→ DINOv3 better in-domain (Kilter 1.2694) but worse on grasshopper zero-shot with same per-board z-norm features;
running decoy-target DINOv3 maskmean to check if this is grasshopper-specific.

### DINOv3 decoy-target confirmation + hybrid features
DINOv3 maskmean 7-board LOO excluding decoy: in-domain Kilter 1.2826, TB1 1.2543, TB2M 1.1200, TB2S 1.1717,
**grasshopper 1.0592**, soill 1.1466, touchstone 1.5383; zero-shot decoy **3.1550** vs mean 3.2948 (DINOv2
maskmean 2.8252, CLS 2.7137) → DINOv3 worse cross-board on both LOO targets; in-domain slightly better.
Started hybrid DINOv2+DINOv3 maskmean (768-d concat `vision_concat_maskmean.npy`) grasshopper LOO.

### Hybrid DINOv2+DINOv3 maskmean features (768-d concat), grasshopper LOO
In-domain: Kilter 1.2733, TB1 1.2644, TB2M 1.1003, TB2S 1.1402, decoy **1.0276**, soill **1.0411**,
touchstone 1.3827 (best decoy/soill in-domain; in-domain between D3-best and D2); zero-shot grasshopper
**2.1580** (vs D2 maskmean 2.0520, D3 maskmean 2.8208). Hybrid keeps D3 in-domain gains and most of D2's
cross-board transfer; decoy-target hybrid running.

### Hybrid DINOv2+DINOv3 decoy-target confirmation
7-board vis-only excluding decoy: in-domain Kilter 1.2768, TB1 1.2652, TB2M 1.1056, TB2S 1.1322,
**grasshopper 1.0418**, soill **1.0316**, touchstone 1.4399; zero-shot decoy **2.7869** vs mean 3.2948
(DINOv2 maskmean 2.8252, CLS 2.7137, DINOv3 3.1550). Hybrid preserves in-domain gains + decent transfer.

## Does DINO size info come from the central bolt/screw hole? + tight-crop test (2026-12-16)
`src/dino_hole_probe.py`: DINOv2 CLS linear-probe CV R² for log(equivalent diameter) after occluding the central
disk (grey 115), and when keeping ONLY the central disk:
- Kilter: original 0.972; occlude r=6/10/14/18 px: 0.972/0.981/0.976/0.972 (no drop!); centre-only r=4/8/12:
  0.438/0.661/0.829
- Grasshopper: original 0.975; occluded 0.981/0.982/0.982/0.950; centre-only 0.162/0.453/0.703
- Tension: original 0.993; occluded 0.991/0.994/0.993/0.996; centre-only 0.916/0.962/0.966
→ The centre hole contains some size scale (especially Tension) but is NOT the source: full-hold silhouette at
fixed physical crop still nearly perfectly determines size. Tight-crop (bbox-normalized shape) + scale FiLM
(`vision_dino2_tight_cls.npy`, 7-board LOO): Kilter 1.2812, TB1 1.2867, TB2M 1.1182, TB2S 1.1671, decoy 1.1489,
soill 1.1203, touchstone 1.4861; zero-shot grasshopper **2.4739** (worse than fixed-crop film 2.0687) → keep
fixed-physical-crop patches; removing size from the image loses more than FiLM scale restores. Tight-cls-alone
run still in progress.

## kNN / linear diagnostics: board, color, position pollution (`src/feature_knn_diagnostics.py`, 2026-12-16)
On all 8 boards' hold patches (4,287 patches, cosine kNN k=15; ridge 5-fold):
- **Board identity**: kNN board classification accuracy **0.885–0.916** (majority 0.161) for all DINO features
  (CLS, maskmean, DINOv3, hybrid) → features strongly cluster by board/style.
- **Color/brightness leakage**: ridge R² predicting per-hold color stats from features: R 0.55–0.65, G 0.51–0.60,
  B 0.46–0.56, saturation 0.44–0.53, brightness 0.53–0.63; Mantel corr(feature distance, mean-RGB distance)
  0.17–0.24; same-board feature distance 0.19–0.34 vs cross-board 0.26–0.44.
- **Position**: ridge R² predicting normalized board x ~ -0.01 (none), y **0.24–0.28** (some vertical
  correlation, likely hold-type/size distribution by row).
- **Size transfer**: linear probe within board R² 0.97–0.99 for log diameter, but kNN regression using OTHER
  boards as database gives LOO-board R² only **~0.28–0.30** → size info is encoded in a board-shifted feature
  space; cross-board kNN on raw features mostly retrieves same-board neighbors (board acc ~90%).
Started LOO-grasshopper sweeps: (A) CLS+maskmean concat (`vision_dino_cls_mask.npy`, 768-d), (B) grayscale
CLS+maskmean (`vision_dino_gray_cls_mask.npy`), (C) PCA-128 of board-z-normalized hybrid DINOv2+DINOv3 maskmean
(fit excluding grasshopper, 88.9% variance) (`vision_hybrid_pca128.npy`).

## CLS+mask concat, grayscale, PCA-128 hybrid experiments (grasshopper LOO, 2026-12-16)
- **CLS + maskmean concat** (`vision_dino_cls_mask.npy`, 768-d): in-domain Kilter 1.2769, TB1 1.2596,
  TB2M 1.1095, TB2S 1.1324, decoy 1.1503, soill 1.0488, touchstone 1.2649; zero-shot **2.4439** (worse than
  CLS 2.1269 / maskmean 2.0520) — added CLS dims overfit cross-board.
- **Grayscale CLS+maskmean** (`vision_dino_gray_cls_mask.npy`): Kilter 1.2783, TB1 1.2775, TB2M 1.1016,
  TB2S 1.1534, decoy 1.0649, soill 1.2228, touchstone 1.5897; zero-shot **2.6953** (worse) — removing color
  hurts; color carries useful hold-type/style signal despite pollution diagnostics.
- **PCA-128 of board-z-normalized DINOv2+DINOv3 maskmean** (768→128, fit excluding grasshopper, 88.9% var):
  Kilter 1.2847, TB1 1.2683, TB2M 1.1036, TB2S 1.1746, decoy 1.0715, soill 1.1426, touchstone 1.4897;
  zero-shot grasshopper **1.9104** (exactV .305, ±1V .714) — **new best unseen-board** (vs raw hybrid 2.1580,
  best single DINOv2 maskmean 2.0520). PCA on concatenated features denoises/regularizes and helps transfer.
- Diagnostics on variants: grayscale board kNN acc still 0.882 → board identity is not only color (shape/style/
  texture too); PCA-128 board kNN .846, color ridge R² even higher (.65–.80; PCA concentrates color variance)
  yet generalizes better → PCA helps via regularization/denoising, not explicit color removal.

## Color-direction erasure attempt (user idea) + PCA dim sweep (2026-12-16)
Linear color-probe direction removal (`src/debias_color_features.py`, `src/debias_color_whitened.py`,
`src/debias_color_whitened_all.py`): fit ridge from features to 5 color stats [R,G,B,sat,bright], QR the
coefficient matrix, project features onto orthogonal complement (P = I - QQ^T).
- Raw feature space: projection removes only 0.8–3.5% variance and grasshopper color R² stays ~0.87–0.91 (train
  boards barely drop because color is redundantly spread across many directions; 5-dim projection not enough).
- After whitening (PCA-whiten on training boards), projection kills color linear predictability on training
  boards (CV R² ≈ 0 / −0.18) but **not on held-out grasshopper** (R² 0.82–0.85; directions/within-board color
  variation are board-specific; only global cross-board color mean is removed). All-board whitened fit also
  leaves per-board within-board color R² .59–.99 (global overall R² ~0) — global linear probes capture between-
  board palette, not within-board color.
- Queued downstream LOO tests of the debiased feature files (hybrid PCA128 `_decolor` and `_wdecolor`); note
  grayscale removal already hurt zero-shot (2.695 vs 2.052) → color is not pure nuisance; better options are
  color-jitter/Reinhard normalization, adversarial color prediction (gradient reversal), or keep color + PCA
  regularization.
- PCA dim sweep (grasshopper LOO): PCA64 (79.3% var) in-domain Kilter 1.2859, zero-shot **2.4399** (worse than
  PCA128 1.9104); PCA256 + decoy-target PCA128 queued/running.

### PCA dimension sweep (hybrid maskmean, grasshopper LOO)
PCA64 (79.3% var) zero-shot 2.4399; PCA128 (88.9%) **1.9104**; PCA256 (95.6%) 2.5026 → 128 is a clear sweet
spot (too few dims lose shape detail; too many keep board/color overfit dimensions). decoy PCA128 confirmation
and color-direction-removal downstream runs queued.
### Generalization push (goal: other indoor walls)
Queued on PCA128 features: `--balanced-boards` (WeightedRandomSampler inverse board size to stop Kilter/board-
style domination) and `--vis-dropout 0.3` (dropout on projected visual token features). Next candidates:
color-jitter/Reninard colour augmentation & feature averaging, adversarial board/color predictor, learnable
adapter/LoRA on DINO with shape-based augmentations, domain-invariant feature scaling.

### PCA-128 decoy-target confirmation
7-board vis-only excluding decoy with PCA128 fit excluding decoy: in-domain Kilter 1.2769, TB1 1.2771, TB2M
1.1118, TB2S 1.1764, grasshopper 1.1078, soill 1.2732, touchstone 1.2218; zero-shot decoy **2.8570** vs mean
3.2948 (DINOv2 maskmean 2.8252, CLS 2.7137, raw hybrid 2.7869) → PCA128 helps grasshopper strongly (2.158→1.910)
but hurts decoy slightly; target-dependent, PCA128 remains best grasshopper config.

## Decolor downstream + balanced-board sampling results (grasshopper LOO, 2026-12-16)
- hybrid PCA128 `_decolor` (raw-space color projection): in-domain Kilter 1.2900; zero-shot **2.2531** (worse
  than baseline PCA128 1.9104)
- hybrid PCA128 `_wdecolor` (whitened color projection): Kilter 1.2873; zero-shot **2.1938** (worse)
  → linear color direction erasure hurts transfer; supports keeping color + PCA regularization.
- `--balanced-boards` (inverse board-size sampling on PCA128): in-domain Kilter 1.3469, TB1 1.2969, TB2M 1.1730,
  TB2S 1.2935, decoy 1.1462, soill 1.0382, touchstone 1.3949; zero-shot **2.8574** (worse than 1.9104) →
  oversampling small boards hurts cross-board transfer/in-domain. dropout run + color-jitter features next.

## `--vis-dropout 0.3` + per-board ZCA whitening (2026-12-16)
- `--vis-dropout 0.3` on PCA128: in-domain Kilter 1.2729, TB1 1.2686, TB2M 1.1324, TB2S 1.2051,
  decoy 1.0642, soill 1.1426, touchstone 1.3637; zero-shot grasshopper **2.3237** (worse than 1.9104) →
  visual feature dropout does not help transfer.
- Added per-board ZCA whitening (`src/zca_features.py`): feature covariance identity per board from unlabeled
  board images only (shrinkage λ=0.05). Queued LOO grasshopper + decoy tests on `vision_hybrid_pca128_zca.npy`.

## Color-jitter multi-view averaged DINOv2 features (grasshopper LOO, 2026-12-16)
4-view average (original + desat 50% + random channel gains + brightness/contrast jitter; foreground only):
- jitmask: Kilter 1.2809, TB1 1.2778, TB2M 1.1189, TB2S **1.1061**, decoy 1.1719, soill 1.3784, touchstone
  1.3620; zero-shot **2.6168** (worse)
- jitcls: Kilter 1.2848, TB1 **1.2397**, TB2M 1.1122, TB2S 1.1103, decoy 1.1196, soill 1.2017, touchstone
  1.2031; zero-shot **2.3327** (worse than CLS 2.1269)
→ color/brightness jitter averaging also hurts cross-board; PCA128 hybrid maskmean remains best zero-shot 1.9104.

## Per-board ZCA whitening results (grasshopper LOO, 2026-12-16)
`vision_hybrid_pca128_zca.npy`: in-domain Kilter 1.2944, TB1 1.3272, TB2M 1.1646, TB2S 1.1867, decoy 1.1898,
soill 1.3151, touchstone 1.5364; zero-shot grasshopper **2.2287** (worse than PCA128 1.9104) → per-board
covariance whitening also hurts. Summary of regularization attempts so far: only PCA128 (1.9104) beats raw
DINOv2 maskmean 2.052 / CLS 2.127; grayscale, color projection, jitter avg, balanced sampling, vis dropout,
ZCA all worse. Next: scale FiLM on PCA128 + smaller model (dim64) to test capacity regularization.

### ZCA decoy-target result
7-board vis-only excluding decoy with per-board ZCA PCA128 features: in-domain Kilter 1.2906, TB1 1.3166,
TB2M 1.1378, TB2S 1.1638, grasshopper 1.0927, soill 1.2876, touchstone 1.6665; zero-shot decoy **2.4981**
vs mean 3.2948 — best decoy zero-shot so far (PCA128 2.8570, raw hybrid 2.7869, DINOv2 CLS 2.7137, maskmean
2.8252). ZCA helps decoy but hurts grasshopper (2.2287 vs 1.9104) → target-dependent again; consider averaging
PCA128 + PCA128-ZCA features/predictions, or evaluate on a third LOO board.

## Capacity sweep on PCA128: scale FiLM wins, dim64 hurts (2026-12-16)
- PCA128 + `--hold-scalar --hold-film`: in-domain Kilter 1.2794, TB1 1.2675, TB2M 1.1189, TB2S 1.2112,
  decoy 1.1431, soill 1.1200, touchstone 1.2472; zero-shot grasshopper **1.8166** — new best zero-shot
  (manifest PCA128 1.9104, CLS+FiLM 2.0687, CLS 2.1269).
- dim64 model on PCA128: in-domain Kilter 1.3795, TB1 1.3618, ...; zero-shot **2.9901** (worse) → capacity
  reduction too aggressive; keep dim128.
Full LOO across all 8 boards now launched with best config (PCA128 per-target fit + scale FiLM).

## Full 8-board leave-one-board-out matrix (per-target PCA128 hybrid + scale FiLM, 1 seed) (2026-12-16)
Each target t: PCA-128 refit on other 7 boards' board-z-normalized concat(DINOv2 maskmean, DINOv3 maskmean),
7-board vis-only mix with `--hold-scalar --hold-film`, zero-shot on target test:
| board | test n | zero-shot MAE | mean baseline | gain |
| kilter | 9556 | 2.3342 | 3.7200 | 1.386 |
| tension9 (TB1) | 2576 | 2.9297 | 3.4849 | 0.555 |
| tension10 (TB2M) | 1703 | 2.1312 | 3.9125 | 1.781 |
| tension11 (TB2S) | 1356 | 1.7597 | 3.8536 | 2.094 |
| decoy | 291 | 3.2495 | 3.2948 | 0.045 |
| grasshopper | 686 | 1.9356 | 3.1005 | 1.165 |
| soill | 75 | 2.8540 | 2.0866 | -0.767 |
| touchstone | 33 | 3.5678 | 3.1746 | -0.393 |
n>=300 boards (6): mean MAE 2.218 vs baseline 3.614, median 2.131; all 8: mean 2.595 vs 3.328.
Beats mean clearly on Kilter/TB1/TB2M/TB2S/grasshopper, near-mean on decoy, worse on tiny soill/touchstone
(test n=75/33). Note: single seed; rerunning identical PCA128+FiLM grasshopper config gave 1.8166 vs 1.9356
(TF32/dataloader nondeterminism ±0.1) → differences <~0.15 are noise; multi-seed confirmation needed.
Summary CSV `results/loo_all_summary.csv`; eval log `results/loo_all_eval.log`.

## Zero-shot bias / few-label calibration analysis (`src/calibrate_unseen.py`, 2026-12-16)
All 8 LOO models show a **large systematic board-level offset** (predictions too high on most boards) while
ranking well (corr 0.61–0.88):
| board | zero-shot MAE | test bias | corr | oracle bias-corrected | k=10 labels | k=20 labels | k=100 |
| kilter | 2.360 | +1.502 | .810 | 2.039 | 2.172 | 2.105 | 2.048 |
| tension9 | 2.946 | +1.710 | .657 | 2.550 | 2.681 | 2.608 | 2.574 |
| tension10 | 2.131 | +1.289 | .860 | 1.876 | 2.003 | 1.912 | 1.889 |
| tension11 | 1.760 | -0.472 | .878 | 1.721 | 1.814 | 1.760 | 1.732 |
| decoy | 3.259 | +2.838 | .682 | 2.301 | 2.360 | 2.336 | 2.307 |
| grasshopper | 1.936 | +1.175 | .819 | 1.688 | 1.776 | 1.725 | 1.700 |
| soill | 2.854 | +2.765 | .607 | 1.816 | 1.907 | 1.831 | 1.786 |
| touchstone | 3.568 | +3.568 | .775 | 1.884 | 2.026 | 1.957 | 1.939 |
Mean across 8 boards: zero-shot 2.602 → oracle bias-corrected 1.984 (affine 1.934); offset calibration from
k labeled climbs: k=1 2.779 (noisy, worse), k=2 2.402, k=5 2.199, k=10 2.092, k=20 **2.029**, k=50 2.004,
k=100 1.997; affine k=20 2.186. → Board scale/offset shift explains most of zero-shot error; ~10–20 reference
grades on a new wall almost close the gap to oracle bias correction (tiny boards gain the most: soill
2.854→1.831, touchstone 3.568→1.957). Report CRR: correlation of predictions between boards is strong; offset
calibration is the practical cheap onboarding step. CSV `results/unseen_calibration_summary.csv`.

## Multi-seed check of LOO zero-shot (PCA128+FiLM): offset variance vs stable ranking
Grasshopper LOO seeds: s0 two runs 1.8166 / 1.9356 (bias +1.08/+1.50), s1 1.9825 (bias +1.077, corr .810,
slope .949, affine 1.724), s2 2.4320 (bias +2.007, corr .834, slope .859, affine 1.627) → zero-shot MAE
1.82–2.43 (large seed spread), but **affine-calibrated 1.63–1.72 is stable** and in-domain Kilter ~1.284–1.289.
Decoy LOO seeds: s0 3.2495, s1 3.6238 (bias +3.224, corr .668, affine 2.294), s2 3.9266 (bias +3.684, corr .701,
affine 2.213) → zero-shot varies 3.25–3.93, affine stable 2.21–2.29, in-domain Kilter 1.28–1.29.
→ Absolute board offset varies strongly across seeds (model calibration/bias not fixed), while relative ranking
(corr ~.81–.83 grasshopper, ~.67–.70 decoy) and calibrated error are much more stable. Treat raw zero-shot MAE
single-seed comparisons as noisy (≥3 seeds or calibrated metric needed); offset calibration is essential.

## Release v1.0.0: final 8-board vision-only model trained & packaged (2026-12-16)
Final model: 8 image-backed boards (Kilter, TB1, TB2M, TB2S, decoy, grasshopper, soill, touchstone),
PCA-128 hybrid maskmean features fit on all 8 boards (`vision_hybrid_pca128_all.npy`, 88.1% var), scale FiLM
(`--hold-scalar --hold-film`), vision-only, MLM init, 15 epochs, seed0 (`ckpt/release_v1.pt`, 1.12M params).
In-domain test: Kilter **1.2872** (exactV .405, ±1V .843), TB1 1.2576, TB2M 1.1181, TB2S 1.1718, decoy 1.2085,
grasshopper 1.0365, soill 1.1427 (n75), touchstone 1.7880 (n33); mean 1.251.
Release assets in `release/` (gitignored, uploaded to GitHub release v1.0.0): `kilter-ml-vision-v1.pt` (wrapped {'enc','cfg','version'}), `config.json`, `metrics.json`,
`pca128_hybrid.npz`, `loo_all_summary.csv`, `unseen_calibration_summary.csv`.
README rewritten from scratch around vision-only design, final results, LOO/calibration story, what didn't work,
release usage, reproduction commands, limitations; new figure `docs/figures/fig_release_v1.png`.

## Board-centered labels (`--center-y`) experiment: negative/mixed (2026-12-16)
Tried removing board offset at source: subtract each training board's mean difficulty from y (drop grade CE,
ce_weight 0) so the model predicts relative difficulty; calibrate a per-board offset on target with k reference
grades. LOO grasshopper & decoy (PCA128+FiLM, seed0):
- grasshopper: pred corr 0.734 (baseline ~.81-.83), oracle bias-corrected 2.013 (baseline 1.688),
  k=20 offset 2.057 (baseline 1.725) → worse
- decoy: corr 0.714 (baseline .68-.70), oracle bias-corrected 2.143 (baseline 2.30), k=20 2.183 (baseline 2.336)
  → slightly better
- mean of the two: k=20 2.120 vs baseline 2.030 → no overall gain; keeping absolute labels + post-hoc offset
  calibration is better. `--center-y` flag kept in mix_train.py; `src/vis_center_sweep.sh`,
  `results/unseen_calibration_centered.csv`.

## ±1V for unseen (LOO) calibration experiments (2026-12-16)
`calibrate_unseen.py` now also records exactV/±1V for zero-shot, oracle bias correction, and k-label offsets.
Across 8 boards: zero-shot ±1V mean **56.9%**; oracle bias-corrected 69.0%; +20 reference grades 68.1%.
Per-board zero-shot ±1V: Kilter 58.4%, TB1 50.5%, TB2M 63.1%, TB2S 71.2%, decoy 44.0%, grasshopper 72.3%,
soill 53.3% (n=75), touchstone 42.4% (n=33). These numbers are now in `results/unseen_calibration_summary.csv`
and the README LOO table; the previous summary table only printed MAE (omission was presentation-only).

## DINO orientation probe (2026-12-16)
Rotated 180 Kilter hold patches by 0/90/180/270°, extracted frozen DINOv2-small/DINOv3 ViT-S/16 mask-mean
features, and ran a 4-way orientation linear probe with train/test split grouped by hold id (no hold seen at
two orientations across splits). Results: DINOv2 4-way grouped accuracy **68.98%**, DINOv3 **70.37%**
(chance 25%); cosine similarity of the same hold changes from 1.0 to 0.563 (DINOv2) / 0.683 (DINOv3)
under 90° rotation. So frozen DINO mask-pooled features strongly encode orientation/opening direction, not
rotation-invariant. Script `src/probe_dino_orientation.py`, JSON `results/dino_orientation_probe.json`.
We have not directly probed grip type or "hold quality" because our boards lack those labels; DINO features
already predict log hold diameter with CV R² 0.97-0.99 (CLS) and board/colour strongly.

## Two-layer visual MLP adapter experiment (`--vis-mlp`) (2026-12-16)
Replaced 128->32 linear visual projection with 128->64 LayerNorm/SiLU/dropout ->32 MLP adapter;
PCA128+FiLM, LOO grasshopper & decoy, seed0, 15 ep (`ckpt/mix_loo_{name}_vismlp_s0.pt`).
Results (`results/unseen_calibration_vismlp.csv`):
- grasshopper: zero-shot 2.224 (base 1.936), corr .767 (base .819), oracle bias-corrected 1.866 (base 1.688),
  k=20 offset MAE 1.918 (base 1.725), k20 ±1V 71.3% (base 76.0%) → worse
- decoy: zero-shot 3.230 (base 3.259), corr .768 (base .682), oracle bias-corrected 1.899 (base 2.301),
  k=20 offset 1.971 (base 2.336), k20 ±1V 69.3% (base 58.1%) → better
- mean of two boards: k=20 1.944 vs base 2.030, ±1V ~70.3% vs ~67.1%; mixed per-board, single seed.
Not adopted into release; flag kept. Need multi-seed confirmation before drawing conclusions.

## Hand-crafted body-tension geometry probe (2026-12-16)
Built 22 climb-level "body tension" layout features from token coordinates (hand-foot / hand-hand / foot-foot
distances normalized by 1.75 m body height, hull area/perimeter, bbox, hand-foot centroid offset, barn-door
proxy, hand span / 0.45 m shoulder width, start-finish span, hold density) and tested whether they explain
release-model Kilter residuals (val n=9270, test n=9556; baseline test MAE 1.2872). Residual correlations
were tiny (max |r| = 0.052 for mean hand-foot distance); ridge on [pred + features] fit on val gives test
MAE 1.2857 (+0.0015, noise), HGB overfits val (1.192) and is worse on test (1.299). Conclusion: simple
layout/body-tension summaries add essentially nothing beyond the current token geometry + set transformer;
richer body mechanics (kinematic pose, beta) would need actual pose/beta supervision or a real body model,
not more hand-crafted pair distances. Script `src/tension_probe.py`, JSON `results/tension_probe.json`.

## Experiment log
- 2026-12-15: built dataset; found/fixed placeholder grade 1.0 + fp leakage; GBDT baseline done (test MAE 1.870,
  exact V 28.7%, ±1 V 68.6%). Sanity plot verified.
- 2026-12-15: `featurize.py` token/climb features; `dataset.py`, `models.py` (SetEncoder), `train.py`;
  sweep1 done (table above). Neural baseline d128L4 3 seeds: test MAE 1.509±0.037, ±1V 0.777±0.011.
  Key finding: geometry-only ≈ GBDT; placement-id embeddings carry the gain.
- 2026-12-15: angle analysis: within-climb grade std across angles ≈1.2; 30°−40° mean −1.25, 50°−40° +1.24;
  39,016 usable climbs have only one usable angle — angle conditioning matters a lot.
