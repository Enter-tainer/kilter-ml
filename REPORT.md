# Kilter difficulty model — overnight report (2026-12-15/16)

Goal: predict Kilter Board difficulty from the hold set + angle; learn what design/training/pipeline
choices matter, with an eye to generalizing to other walls. Research log & details: `NOTES.md`.

## TL;DR — best model

**SetEncoder d128 × 4 layers (SwiGLU, AttnRes, emb-norm) + masked-hold soft-target pretraining
(12 ep, 15% holds masked, distance-kernel placement target) → 15-epoch fine-tune**
(regression SmoothL1 + 0.3·CE over 24 grade bins; sample weight √log(1+asc)).

Test set (8,608 climb×angle rows, 52.7k distinct climbs, fingerprint-grouped split):
- **MAE 1.303 ± 0.004** (Kilter difficulty-id scale, 1 id ≈ half a Font grade)
- **±1 V-grade 83.4%**, exact V 39.3%, ±1 id 65.8%
- 1.13M params, ~100 s training on a 5060 Ti 16G

Progression (test MAE / ±1V / exactV):
| model | MAE | ±1V | exactV |
|---|---|---|---|
| mean predictor | 3.699 | — | — |
| GBDT geometry baseline (25 feats) | 1.870 | 68.6% | 28.7% |
| SetEncoder scratch d128L4 (3 seeds) | 1.509±0.037 | 77.7% | 35.4% |
| + SwiGLU + AttnRes + emb-norm ("combo") | 1.450±0.020 | 79.1% | 36.3% |
| best grid point d192 L4 (2.5M) | 1.440±0.002 | 79.5% | 36.4% |
| **+ soft-MLM pretrain → fine-tune (final)** | **1.303±0.004** | **83.4%** | **39.3%** |

## Data pipeline (src/build_dataset.py, featurize.py)
- Sources: Boardsesh snapshot `kilter1.db` (2026-10-03, layout 1: 385,746 climbs) + legacy Aurora
  `kilter_old.db` for geometry (692 placements → holes x/y inches, placement_roles, difficulty_grades).
- Clean: drop unlisted (88,745), 2–60 holds filter (209), no start/finish (2), parse failures (0);
  drop placeholder `difficulty_average == 1.0` junk (111 usable rows); duplicate hold-sets (2,631 climbs
  in 1,221 fp groups) → **split grouped by fingerprint** 80/10/10.
- Kept 296,790 climbs (3.81M hold tokens); 349,779 (climb×angle) samples; **86,541 usable** (asc≥5,
  grade 10–33): 69,227 train / 8,706 val / 8,608 test (52,720 distinct climbs).
- Validation: parsed hole bounds == `edge_*` fields 500/500; 12-climb render `reports/sanity_climbs.png`.
- Features: per hold x,y (m), nearest-hold / nearest-hand / nearest-foot distance, y-rank, role/set/placement
  embeddings; per climb bbox etc; angle embed + scalar. 692-placement ids encode physical hold identity.

## What worked (and by how much, test MAE)
- **Masked-hold pretraining (biggest win): 1.450 → 1.303** (−0.15). Mask 15% of holds, predict
  placement/role/set/xy on 267k unlabeled climbs (train+val only), then fine-tune.
  - hard 692-way CE placement: 1.314±0.005 (3 seeds)
  - **soft spatial target (Gaussian kernel σ=6cm over 692 placements + expected-distance 0.5): 1.303±0.004**
  - linear probe (frozen encoder + head): 1.872 → the gain requires fine-tuning, not a frozen feature extractor
  - 30-epoch scratch control: 1.436 → not just extra compute
- SwiGLU FFN: 1.509 → 1.455 (real, 3 seeds). AttnRes + emb-norm: small (~0.03 each), combo 1.450.
- Scale grid: d128→d192 gives ~0.02 (best 1.440 at d192 L4); d256 / L6 gives nothing more; d64 loses ~0.05.
- angle-Film / mean-pool: small in-dist win (~0.02) but do not stack with pretraining.
- Heteroscedastic Laplace NLL head (μ, b): MAE unchanged (1.301–1.305); mean predicted scale b≈1.17–1.18
  grade steps ≈ the empirical near-duplicate label disagreement (|Δ| median 1.25) → sensible uncertainty.

## What didn't matter / negative results
- Placement-id embeddings removed → 1.835 (same as GBDT geometry 1.870): hold-identity is where the
  scratch model's edge comes from. OOD probe (5% placements held out, 42% climbs excluded from training):
  OOD test 1.559 vs same-model normal test 1.562 → no penalty for *some* unseen placement ids (a climb has
  ~13 holds, few unseen). Cross-board still needs a hold-type/visual embedding to replace the id signal.
- CE auxiliary weight (0 / 0.3 / 1.0), sample weighting (none / √log / log), min-asc=2 (2× noisier data),
  qk-norm, layer-scale, short conv, more heads: all within seed noise.
- Centroid-relative coords and 3D gravity frame (x, y·cosθ, y·sinθ): no in-distribution change (±0.003).
  Kept for future cross-board/curved-wall work but not needed on flat boards.
- Leave-one-angle-out (train 40° only): test 30°/45°/50° MAE 3.4/5.0/7.0 — model cannot extrapolate the
  angle→grade shift it never saw (labels shift 30°−40°=−1.25, 50°−40°=+1.24). Not a geometry failure.
- Near-duplicate analysis: Jaccard≥0.7 covers only 6% of climbs; those pairs' same-angle |Δgrade| mean 1.25
  → irreducible label noise ≈ 1 grade; exact twins are rare (1%), so kNN retrieval has limited reach.
- Pretrained + angle-Film/pool-mean (1.316) ≈ pretrained alone; d192 pretrain→fine-tune worse (1.334).

## Same climb → difficulty at different angles (`src/curve.py`)
Curve model: encoder is angle-agnostic; pooled climb embedding + 15 learned angle tokens → per-angle MLP
head outputs the whole 0–70° curve in one forward pass; loss = weighted SmoothL1 over observed angles only
(52,720 climbs with ≥1 usable angle; 13,600+ climbs have ≥2 angles). Compare with the per-sample model
(which already takes angle as input and can simply be queried at 15 angles).

| model | test MAE (all observed entries) | multi-angle climbs (n=1,361) | Δ(angle) corr | Δ MAE |
|---|---|---|---|---|
| curve model, scratch | 1.534 | 1.487 | 0.669 | 1.210 |
| curve model, soft-MLM pretrain (2 seeds) | 1.318 (1.323/1.313) | 1.259 | 0.682 / 0.692 | 1.176 |
| per-sample best (soft-MLM pretrain) | 1.303 | — | — | — |

Findings: (1) yes — difficulty at any angle is predictable, and pretraining helps here too (1.534→1.318);
(2) joint curve model is within ~0.015 MAE of the per-sample model and gives a consistent full curve from
one forward pass, plus uncertainty from the per-angle distribution; (3) predicted angle-differences track
true differences with r≈0.68–0.69 (Δ MAE ≈1.17 id) — the angle slope is learnable but noisy, and angles with
few labels (65–70°) stay worse (1.4–1.9 MAE); (4) leaving an angle completely out of training still fails
(to be fixed via angle-normalized difficulty or smooth/monotonic curve parametrisation).


## Cross-board: Kilter → Tension (first results)
Tension layout 9 built with `src/build_cross.py` (72,868 climbs → 67,958 cleaned, 303 placements,
26,691 usable climb×angle rows). Zero-shot Kilter model (no Tension labels, pid embedding zeroed) gets
test MAE 3.045 (mean predictor 3.485, in-domain Tension from scratch 1.509) → no zero-shot transfer.
But **initialising from Kilter pretraining helps Tension fine-tuning**: scratch 1.509 → soft-MLM encoder
init 1.415 → Kilter supervised init 1.342 (n=2/2/1 seeds). 5% few-shot runs were invalid (too few
optimizer steps at fixed epochs) and need a step-matched rerun.


## Data refresh (2026-12-15 snapshot)
Rebuilt on the newer Boardsesh `kilter/1` snapshot (396,541 climbs; 308,976 clean climbs, 94,987 usable
rows, +9.8%) with the same recipe, 3 seeds: test MAE **1.307 ± 0.001**, exact V 40.1%, ±1 V 83.4% — vs
1.303 ± 0.004 on the Oct snapshot. No meaningful gain from +10% data (label-noise dominated).
Also added: `KILTER_SNAPSHOT`/`KILTER_OUT` env support, `run_v2.sh`, `tension2.sh`, `gradecond_v2.sh`.

## Grade-conditioned MLM & Tension follow-ups
- `pretrain.py --grade-cond` (grade-bin token injected into pretraining, unknown at inference): v2 fine-tune
  1.304±0.005 vs 1.307±0.001 unconditional → no measurable gain (negative result).
- Tension: Kilter-supervised init 3 seeds 1.373±0.030 (scratch 1.509, MLM init 1.415); **step-matched 10%
  few-shot**: scratch 1.853 → MLM init 1.667 → supervised init 1.649 → Kilter init helps most with little data.

## Multi-board mix, mirror aug, engineering & generalization (2026-12-16)
- Built MoonBoard 2016 processed dataset from the Boardsesh 2026-12-15 snapshot + catalog (96,704 climbs,
  38,420 usable train/val/test samples); verified Tension layout 9 mirror permutation (303/303) and added
  `--mirror-aug` (Tension single 1.5248 → 1.4606, mirror TTA 1.4521 → 1.4212).
- 3-board joint training (`mix_train.py`, Kilter v2 + Tension + MoonBoard, payload MLM init, mirror aug):
  test MAE Kilter 1.3026 / Tension 1.2583 / Moon 0.6815 (Moon mean baseline 1.581; labels integer & peaked).
- Engineering: `FastKilterDataset` CSR token cache + vectorised collate (`--fast`): loader epoch 3.42s →
  0.19s, full epoch 8.46s → 6.64s.
- Role-dropout (`--role-dropout 0.5`): full-role 1.3119, ordinary-wall/heuristic eval 1.3563 vs 2.2258 for
  baseline model → role-optional single model works on unlabelled gym walls.
- Angle-normalised head (`--angle-param linear`): unseen 30° 2.1226 → 1.6073; in-domain 1.3146.
- Interval target from Boardsesh grades interval (`--interval-loss`): 1.3160, no gain.
- Hold visual embedding (Tension): cropped per-hold 96×96 patches from the set-layer renders (100% of 303
  centres aligned), DINOv2-small 384-d features; unseen-hold OOD MAE 2.6236 (pid) → **1.7694** (pid+vis) /
  **1.7589** (vis only), seen unchanged (1.7188→1.7145/1.6779); full-data in-domain 1.4957 → 1.4939.
  Kilter vision still blocked (no images); TB2 layouts 10/11 images available for TB1→TB2 transfer next.

## Cross-board vision completed (2026-12-16)
- Kilter images recovered via Climbdex mirror (`climbdex.com/board-images/kilter/...`): 692 placements, 641 have
  hold pixels (51 top-row 12x14 holds absent from layer PNG → gray placeholder), DINOv2 features [692,384].
- Tension TB2 Mirror/Spray, decoy, grasshopper, soill, touchstone: cleaned datasets + clean 96x96 hold patches +
  DINOv2 features built (`results/cross_vision_*.json`).
- Unseen-hold OOD (4% placements unseen, pid → pid+vis → vis-only): Kilter 1.457→1.434→1.398; TB1 2.624→1.769→1.759;
  TB2 Mirror 1.786→1.714→1.672; TB2 Spray 1.948→1.734→1.702; Decoy 1.981→1.627→1.526; Grasshopper 1.452→1.209→1.202;
  soill/touchstone test sets too tiny (22/14 rows) to conclude. Figure `docs/figures/fig_vision_crossboards.png`.

## Vision channel in multi-board mix (2026-12-16)
- 8-board mix no-vis: Kilter 1.303 / TB1 1.335 / TB2M 1.204 / TB2S 1.194 / decoy 1.298 / grasshopper 1.149 /
  soill 0.979 / touchstone 1.503 (small-board single-board scratch was ~2.0/1.45 → joint transfer helps).
- Adding vision_table (`--vision`) degraded seen-hold test MAE on 7/8 boards (+0.04–0.10) at best-val ep14:
  pid memorization dominates in-domain; vision is for unseen holds (OOD vis-only best). Next: pid-dropout or
  vision-only branch in mix, not naive fusion.

## Pid-dropout & cross-board zero-shot follow-ups (2026-12-16)
- Sample-level pid-dropout 0.5: TB2 Mirror seen/OOD 1.555/1.585 (vs pid+vis 1.647/1.714), TB2 Spray 1.583/1.692;
  no help on Kilter/TB1; vis-only still best on most OOD boards. 8-board mix vision+pid-dropout recovers most of
  vision's in-domain damage (Kilter 1.403→1.378) and beats no-vis on decoy/grasshopper, but no-vis best overall.
- TB1→TB2 zero-shot vision-only fails (TB2M 5.30 vs mean 3.91; TB2S 4.85 vs 3.85) — cross-board needs joint
  training/board conditioning (as the 8-board mix already does).

## Mix OOD holdout check (2026-12-16, `mix_train.py --ood-holdout 0.04`)
8-board mix, 22ep seed0, per-board 4% placements unseen; test seen→OOD: no-vis vs vision+pid-dropout0.5:
Kilter 1.359→1.365 (seen 1.359→1.451); TB1 OOD 1.470→1.403; TB2M OOD 1.330→1.380; TB2S OOD 1.529→1.355;
decoy OOD 1.575→1.673; grasshopper OOD 1.310→1.237; soill OOD 1.035→1.347; touchstone OOD 2.02→1.63.
Pooled OOD 1.390→1.371 (−0.019, mixed per board); in-domain cost on Kilter/Tension. OOD gain not free.

## 8-board mix confirmed (3 seeds) + MoonBoard + role-dropout (2026-12-16)
No-vis 8-board mix mean±std (seeds 0-2): Kilter 1.3032±0.0046 (single-board 1.3079), TB1 1.3277±0.0091,
TB2M 1.1965±0.0210, TB2S 1.2077±0.0120, decoy 1.2395±0.0597, grasshopper 1.1148±0.0334, soill 1.1564±0.1538,
touchstone 1.4562±0.0644. 9-board (+MoonBoard) seed0 adds Moon 0.6694 with all others unchanged.
Role-dropout0.5 in mix is in-domain-neutral (TB1 1.3192, Kilter 1.3120) and adds ordinary-wall robustness.
Flagship is now the 8/9-board no-vis mix (not the single-board Kilter model).

## Temporal split check (2026-12-16)
Train on climbs published <2025 (59,265 rows), test on 2025+ (6,212 rows; MLM-init): val 1.2445 → temporal test
**1.4568** (scratch 1.6489); random-split reference 1.3079. 2025+ climbs have half the votes (asc median 7 vs 13)
& slightly harder label mix (mean 19.80 vs 19.21; mean-pred 4.39 vs 3.70) → gap mostly test composition/noise,
not grade-scale drift (drift ~1.5% rows >0.5 id). 24% usable rows lack published_at (excluded). MLM pretrain
still saw all climbs unlabeled (caveat).

## Unseen-board zero-shot (leave-one-out)
7-board mix without grasshopper evaluated on grasshopper test with unknown placement/set rows: MAE 3.0657
(zero) / 4.2010 (mean) vs mean baseline 3.1005, in-mix 1.11 → zero-shot on an unseen board fails; need labels
for fine-tune/mix. (`src/eval_unseen_board.py`)

## Unseen-board few-shot curve (grasshopper, LOO checkpoint)
Zero-shot 3.07 → 1% climbs 2.10 → 3% 1.92 → 5% 1.72 → 10% 1.44 → 25% 1.31 (full-mix reference 1.11; mean 3.10).
Fine-tuning an LOO 7-board model with new pid/set rows recovers usable accuracy from a few hundred labels.

## Strict temporal MLM (no future climbs in pretraining)
MLM pretrained only on pre-2025 climbs (147,858) → temporal test 1.4976 vs transductive 1.4568 (scratch 1.6489):
leakage worth only ~0.04; temporal gap mostly newer/less-voted test composition.

## Uncertainty calibration
Laplace NLL head test MAE 1.3044; coverage 80/90/95% nominal → 78.0/91.6/96.8% empirical, center (50%) too narrow
(41.9%); corr(b,|err|)=0.20; b ignores vote count (asc input missing) even though MAE rises 1.13→1.45 as asc falls.
Boardsesh [grade_low,high] covers y only 63.9%, uncorrelated with b. Figure fig_calibration.png.

## Asc-feat NLL calibration follow-up
Per-sample log1p(asc)/5 cfeat (7th col, Fast+normal datasets, expanded glob_proj): test MAE 1.3029 vs 1.3044;
b slightly vote-aware (1.197→1.152 across asc buckets) but corr(b,asc)=-0.014; coverage 50/63/80/90/95% →
40.7/55.4/76.9/89.8/96.0%, center still undercovered → Laplace shape limit; try mixture/quantile/conformal next.

## Conformal calibration (val → test)
Nominal 50/80/90/95 coverage: Laplace b 40.7/76.9/89.9/96.0 (width90 5.42) → global split conformal
49.1/78.2/89.1/94.5 (5.31); per-asc-bucket conformal equalizes coverage across vote-count buckets. Use conformal
intervals for reporting rather than raw b.

## Unseen-board zero-shot with vision (LOO vision+pd0.5 model)
Grasshopper test: 4.075 (vis, zero rows) / 3.995 (vis, mean) vs baseline 3.10 and no-vis LOO zero-shot 3.066 →
hold images don't rescue unseen-board zero-shot. Few-shot labels remain the route.

## Vision-only mix + unseen-board zero-shot breakthrough (2026-12-16)
No pid embeddings, no board/set conditioning; geometry + DINOv2 hold features. 7-board LOO (no grasshopper):
in-domain Kilter 1.2830 (beats no-vis mix 1.3032), TB1 1.2570, TB2M 1.1064, TB2S 1.1515, decoy 1.1035, soill
1.1917, touchstone 1.2462; **zero-shot grasshopper MAE 2.1269** (exactV 27.7%, ±1V 62.8%; mean 3.10) vs
3.07 no-vis LOO / 4.07 vis+pid. Architecture experiments now focused on vis-only. Hold absolute-size features
extracted from patch silhouettes (hold_size_feats.npy in each processed dir).

## Vision-only arch sweep results (2026-12-16)
Baseline CLS/proj32 Kilter 1.2830, zero-shot 2.1269; patchmean zero-shot 2.895 (worse); proj64 3.148 (worse);
**scale FiLM (scalar log size + border/empty → γ,β residual) zero-shot 2.0687 (±1V .671), Kilter 1.2867** —
best zero-shot; DINO CLS already linearly encodes hold size (R² .97–.99) so conditioning > extra contour features.

## Scale FiLM + surface geometry results (2026-12-16)
Film-only zero-shot 2.0687; adding surface-distance geometry (center dist − r_i − r_j) improves in-domain
(Kilter 1.2792 new best, TB1 1.2502) but hurts zero-shot (2.2168) due noisy cross-board radii → keep film-only
for unseen board; clean masks before using geometry radii.

## Mask-aware DINO pooling results (2026-12-16)
Maskmean 8x8 token pooling: zero-shot grasshopper **2.0520** (exactV .265, ±1V .675; best), Kilter 1.2890;
maskmean+FiLM zero-shot 2.2031 (Kilter 1.2824, TB2M 1.1005). Best unseen-board config = maskmean (no FiLM).

## Second LOO target: decoy (2026-12-16)
Vis-only 7-board (excl. decoy): maskmean zero-shot decoy 2.825 vs CLS 2.714 (mean baseline 3.295); grasshopper had
maskmean 2.052 < CLS 2.127. Vision-only beats mean on both targets; feature ranking target-dependent.
DINOv3: transformers 4.57.6 has DINOv3ViTModel, but facebook/dinov3-* weights are gated-manual + no HF token →
blocked until license accepted / HF login.

## Vision-only few-shot curves (2026-12-16)
Grasshopper zero-shot 2.052 → 1% 1.526 → 3% 1.434 → 5% 1.342 → 25% 1.229; decoy zero-shot 2.832 → 3% 1.908 →
25% 1.389. Vision-only + tiny fine-tune beats pid few-shot (pid 1% 2.10, 25% 1.31 on grasshopper).

## DINOv3 results (2026-12-16)
Non-gated timm/vit_small_patch16_dinov3.lvd1689m mapped into transformers DINOv3ViTModel. Grasshopper LOO:
DINOv3 maskmean Kilter 1.2694 (new best) but zero-shot grasshopper 2.821 vs DINOv2 maskmean 2.052; DINOv3 CLS
zero-shot 2.589 vs DINOv2 CLS 2.127. Better in-domain, worse cross-board with per-board z-norm features.

## Feature-variant results (2026-12-16)
CLS+mask concat zero-shot 2.444; grayscale concatenated 2.695 (color removal hurts); **PCA-128 hybrid maskmean
zero-shot 1.9104 (exactV .305, ±1V .714) — new best**, in-domain Kilter 1.2847. Feature diagnostics: board kNN
acc .89-.92 (board-style pollution strong, survives grayscale .88); color ridge R² .5-.65; PCA improves by
denoising even though color predictability rises.

## Full 8-board LOO matrix (2026-12-16, 1 seed, PCA128 hybrid + FiLM)
Zero-shot MAE / mean baseline: Kilter 2.334/3.720, TB1 2.930/3.485, TB2M 2.131/3.913, TB2S 1.760/3.854,
decoy 3.250/3.295, grasshopper 1.936/3.101, soill 2.854/2.087 (n=75), touchstone 3.568/3.175 (n=33).
6 boards n>=300: mean 2.218 vs baseline 3.614. Single-seed rerun variance ~0.1 → multi-seed needed.

## Zero-shot board offset / few-label calibration (2026-12-16)
Zero-shot MAE across 8 LOO boards: 2.602 mean; predictions have large board offset (bias +1.2 to +3.6 on most
boards) despite high rank correlation (corr .61-.88). Oracle bias correction → 1.984; offset from k=10/20
labeled climbs → 2.092/2.029 (k=50 2.004, k=100 1.997). So ~10-20 reference grades calibrate a new wall;
tiny boards (soill 2.85→1.83, touchstone 3.57→1.96) gain most. CSV unseen_calibration_summary.csv.

## Multi-seed LOO zero-shot stability (2026-12-16)
Grasshopper seeds 0/1/2 zero-shot 1.82–2.43 (bias +1.08..+2.01) but affine-calibrated 1.63–1.72 stable;
decoy seeds zero-shot 3.25–3.93, affine 2.21–2.29; in-domain Kilter ~1.284–1.289. Single-seed raw zero-shot
comparisons noisy → report calibrated metrics / ≥3 seeds.

## Suggested next steps (priority, updated 2026-12-16)
1. **Absolute hold size & shape features (high priority)**: physical size measured from patches
   (`hold_size_feats.npy`: area in², equivalent diameter, bbox, clipped flag, fg fraction); size correlates with
   difficulty (Kilter r=-0.28, grasshopper r=-0.16). First 3 integrations all hurt vis-only zero-shot
   (2.13→2.52–2.77) and mostly hurt in-domain (residual-projection variant: Kilter ≈1.284, soill 0.973 better,
   touchstone 1.470 worse) → needs cleaned masks (remove clipped border holds: touchstone 49%, TB2 13%),
   size-only scalar/gated feature, mask-aware pooling, color+shape descriptors, or fold size into DINO input.
2. **Vision-only architecture sweep**: visual projection width/MLP (32→64/128), DINOv2 CLS vs patch-token mean
   vs base/with-registers, higher resolution, LoRA/fine-tuned DINOv2, SAM3 masks; grip-type supervision from
   Roboflow/Kaggle 6-class hold datasets (no ready HF grip classifier weights; HF has detection-only models).
3. **Unseen-board generalization benchmark**: test vis-only zero-shot/few-shot on multiple LOO target boards
   (grasshopper 2.13 vs mean 3.10 currently), add hold-size/type features, track per-board zero-shot.
4. **Wall-shape generalization**: world3d coords + synthetic curved-wall MLM/pretraining (unlabeled warps).
5. **Data gaps**: Kilter 51 empty vision patches, touchstone clipped patches, Tension TB1 Oct snapshot refresh,
   Kilter Homewall layout 8 dataset, SoiLL/Touchstone tiny data.
6. **Flagship & reporting**: consolidate 8/9-board vis-only vs pid mix multi-seed; use split-conformal
   intervals for reported uncertainty.

## Reproduce final model
```bash
cd src
PY=python   # torch + deps
$PY pretrain.py --dim 128 --layers 4 --epochs 12 --batch 512 --lr 5e-4 --soft --out ckpt/mlm_soft.pt
$PY train.py --dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 \
     --swiglu --attnres --emb-norm --pretrained ../ckpt/mlm_soft.pt --seed 0 --tag final
```
