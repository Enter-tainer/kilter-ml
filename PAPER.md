# Grading Unseen Walls: Vision-Only Bouldering Difficulty Prediction and Board-Offset Calibration

<p align="center"><b>Anonymous CVPR submission</b><br>Paper ID: XXXX (placeholder)</p>

## Abstract

Difficulty prediction for indoor bouldering is usually trained and evaluated on a single board, where placement identifiers and board-specific tokens can memorize the hold catalog and a community's grade scale. We instead study what transfers to a new indoor wall. A climb is an unordered set of holds; each hold is represented by wall geometry, semantic role, a shared set embedding, and a visual embedding of the physical hold computed by frozen DINOv2 and DINOv3 encoders with silhouette mask pooling. A 1.12 M-parameter set transformer is trained jointly on eight indoor boards (164,027 cleaned climbs, 4,287 placements), with placement-ID embeddings and board tokens deliberately removed. Under a leave-one-board-out protocol, the model transfers to unseen walls: on the five targets with test $n \geq 300$, zero-shot MAE is **2.227** versus **3.615** for a target-split mean predictor, and **2.022** after estimating one additive board offset from 20 reference grades. Across all eight targets, mean MAE decreases from **2.602** zero-shot to **2.029** with 20 reference grades, compared with an oracle bias correction of **1.984**. In-domain, the released model reaches **1.287** MAE on Kilter (84.3% within $\pm 1$ V-grade) and **1.251** averaged over the eight boards. The dominant remaining cross-board error is a per-board grade-scale offset rather than a failure of ranking: 10–20 labeled climbs on a new wall anchor the scale without retraining. We release model v1.0.0 together with its PCA transform, metrics, and calibration tables.

## 1. Introduction

Standardized training boards—Kilter, Tension, Decoy, Grasshopper, So iLL, Touchstone, and others—record bouldering problems as an unordered set of holds placed on a fixed wall layout, a wall angle, and community-assigned difficulty grades. These databases contain large numbers of climbs with repeat grades, which makes data-driven difficulty prediction attractive for route-setting assistance, gym navigation, and studying grading bias [17,15,16,18,19]. However, a climbing grade is not an intrinsic property of a hold set alone: it also reflects the community and grade scale of a particular wall. A model that learns a board's placement vocabulary and grade distribution can be accurate in-domain while failing on a wall whose hold catalog and community calibration it has never seen.

A practical difficulty model should answer a concrete question: given the holds, their positions, roles, wall angle, and photographs of the physical holds, how difficult is the climb on a new indoor wall? The model must not depend on placement identifiers or a board token, since those encode precisely the board-specific information that is unavailable for a new wall. The remaining cues—hold geometry, reach, roles, hold appearance, and wall angle—are what a climber actually sees and uses.

We build and analyze such a vision-only model. Each climb is an unordered set of hold tokens; a token combines six geometric features, a role embedding, a shared set embedding, a mask flag, and a 32-dimensional projection of frozen DINOv2 and DINOv3 features extracted from a fixed-physical-scale hold photograph through a silhouette mask. Hold scale enters through a zero-initialized FiLM conditioning path. A four-layer set transformer with 1.12 M parameters predicts the grade and an auxiliary 24-bin grade distribution. There is no placement-ID embedding and no board token.

We evaluate the model on eight image-backed boards with fingerprint-grouped splits and a leave-one-board-out (LOO) protocol: for each target board, the PCA transform is refit without that board and the model is trained on the other seven boards only. The results show a clear separation between what transfers and what does not. On unseen boards, raw predictions correlate strongly with true grades (Pearson $r = 0.61$–$0.88$) but carry a board-dependent additive bias. Consequently, a single scalar board offset estimated from 10–20 labeled climbs on the target wall recovers most of the transferable signal. On the five LOO targets with test $n \geq 300$, zero-shot MAE falls from 3.615 (target-split mean predictor) to 2.227, and to 2.022 after 20 reference grades; across all eight targets, mean MAE falls from 2.602 to 2.029 (oracle bias correction 1.984).

![Figure 1: Vision-only bouldering difficulty prediction and transfer to unseen walls.](docs/figures/paper_fig1_teaser.png)

**Figure 1: Vision-only bouldering difficulty prediction and transfer to unseen walls.** **(A)** A real Kilter Board climb (*Lack of Faith*, 11 holds, 40° wall) shown as its unordered hold set and actual hold photographs; ring color denotes role (green start, blue hand, red finish, gray foot). **(B)** Overview of the vision-only model: geometry, role, shared set embedding, and a frozen DINOv2 + DINOv3 hold-photo embedding enter a 4-layer, 1.12 M-parameter set transformer; placement-ID embeddings and board tokens are removed. **(C)** Leave-one-board-out transfer averaged over the five targets with test $n \geq 300$: target-split mean predictor 3.615, zero-shot 2.227, and 2.022 after estimating one board offset from 20 reference grades. For reference, the in-domain Kilter test MAE of the released model is 1.287. Lower is better.

**Contributions.**

- **A vision-only difficulty model.** A 1.12 M-parameter set transformer over unordered hold tokens with geometry, roles, a shared set embedding, hold-scale FiLM conditioning, and frozen DINOv2 + DINOv3 mask-pooled hold features. Placement-ID embeddings and board tokens are absent by design.
- **An eight-board cross-wall benchmark.** Eight image-backed indoor boards (4,287 placements; 164,027 cleaned climbs) with hold-set-fingerprint-grouped splits, in-domain evaluation, and leave-one-board-out zero-shot evaluation using exact-V and $\pm 1$-V accuracy as well as grade-ID MAE.
- **A label-cost analysis for new walls.** A calibration curve over all eight LOO targets showing that 10–20 reference grades reduce mean MAE from 2.602 to 2.029, close to the 1.984 oracle bias correction. The remaining error is largely a board-level offset, not a loss of ranking ability.
- **Diagnostics, negative results, and an open release.** Feature probes, seed-variance checks, documented negative results, and release v1.0.0 (checkpoint, PCA transform, metrics, calibration tables; code MIT-licensed).

## 2. Related Work

### 2.1 Learning to grade climbing routes

Data-driven bouldering grade estimation has mostly been studied on standardized boards, especially MoonBoard. Onishi et al. [15] propose a two-step model that first estimates individual hold difficulty and then combines hold arrangement, reporting up to 65.5% accuracy over 13 classes on 11,906 problems. Patricio et al. [16] transform the representation of handholds and hand assignments using expert knowledge and a cascading classifier ensemble, reporting improved ordinal classification and explainability on MoonBoard data. Andric et al. [18] model route grade prediction as a knowledge-based regression and rating-prediction problem, while Dharma and Fushimi [19] use a permutation-invariant SetTransformer for MoonBoard 2024 grade prediction with stacking and ordinal regression. O'Mara and Mahmud [17] survey machine and deep learning approaches to climbing difficulty and emphasize the grading-bias and domain-specificity problems.

Our work differs in setting and supervision. Rather than maximizing accuracy on a single standardized board, we evaluate whether one model trained on seven boards can grade climbs on a completely unseen wall. We also deliberately remove the board-specific mechanisms—placement-ID embeddings and board tokens—that make single-board models accurate but prevent this transfer, and we quantify the label cost of calibrating a new wall's grade scale.

### 2.2 Set-structured and permutation-invariant models

A climb has no canonical hold order. Deep Sets [2] and the Set Transformer [3] provide permutation-invariant architectures for unordered sets; the latter builds on multi-head self-attention [1]. Our encoder is a small pre-LayerNorm transformer over hold tokens with SwiGLU feed-forward blocks [8], embedding LayerNorm, attention residuals, and FiLM conditioning [9] from hold-scale descriptors. We use a learned `[CLS]` token and masked mean pooling over hold tokens; no positional ordering of holds is supplied.

### 2.3 Frozen vision features and segmentation

Vision Transformers (ViT) [4] provide strong general-purpose image features. DINOv2 [5] and DINOv3 [6] learn robust visual representations without supervision and expose patch-token features at multiple grids. We use frozen DINOv2-small and DINOv3 ViT-S/16 features, mask-pooled with a silhouette mask derived from the neutral-gray patch background. As a validation check for the silhouette masks on Tension, we compare against point-prompted SAM 3 [7] masks; SAM 3 is used only for this check, not for training or inference. Frozen visual features are compressed with PCA fitted across boards and projected to a small per-hold token embedding.

### 2.4 Domain generalization and calibration

Domain generalization benchmarks such as DomainBed [12] show how sensitive out-of-domain conclusions are to model selection and tuning, and domain-divergence theory [13] relates target error to source error plus a domain discrepancy term. The board shift studied here is a structured version of this problem: the target board has its own hold catalog, appearance statistics, and community grade scale. Instead of an algorithmic domain-generalization objective, we remove board-specific inputs and ask how much of the residual shift is a single scalar calibration error. Conformal prediction [14] provides distribution-free interval coverage; our experiments with an uncertainty head and split conformal intervals improved coverage diagnostics but left the board-offset error dominant, so the released recipe focuses on point calibration and does not ship interval guarantees.

## 3. Method

### 3.1 Problem formulation

A climb on board $b$ is a pair $\mathcal{C} = (H,\alpha)$, where $\alpha$ is the wall angle and

$$H = \{h_i\}_{i=1}^{m}, \qquad h_i = (r_i, \mathbf{q}_i, s_i, I_i)$$

is an unordered set of $m$ holds. Here $r_i$ is the hold role (start, hand, finish, or foot), $\mathbf{q}_i$ is the hold position on the wall, $s_i$ contains physical hold-scale descriptors, and $I_i$ is the hold photograph. A placement index is used internally only to retrieve the cached per-placement visual and scale features; it is never embedded as a model input. The target $y \in [10, 33]$ is the community difficulty average on Kilter's 24-step Font-style grade-ID ladder, treated as a continuous regression target during training. For evaluation we map rounded grade IDs to V-grades with the board grade table and report grade-ID MAE, exact-V accuracy, and $\pm 1$-V accuracy.

For the cross-board problem, the hold catalog, photographs, and grade table belong to the target board $b$. A board-specific model may use placement IDs of $b$; a transferable model may not. Our model uses only geometry, roles, hold photographs, wall angle, and a shared set embedding that carries no board identity.

### 3.2 Data and splits

We use public Boardsesh snapshots [20] of eight indoor boards together with board catalogs and hold artwork obtained via BoardLib/Boardsesh [21]:

- **Kilter Board Original** (layout 1): 692 placements, 94,987 usable climbs;
- **Tension Board 1** (layout 9): 303 placements, 26,691 usable climbs;
- **Tension Board 2 Mirror** (layout 10) and **Tension Board 2 Spray** (layout 11): 690 placements each, 17,602 and 13,837 usable climbs;
- **Decoy** (458 placements, 3,066 usable climbs), **Grasshopper** (466, 7,055), **So iLL** (340, 445), and **Touchstone** (648, 344).

Across the eight boards this yields **4,287 placements** and **164,027 cleaned usable climbs**. A climb is kept when it is listed, non-draft and non-hidden, has parseable hold frames, 2–60 holds, at least one start and one finish, a valid grade ID in $[10,33]$, and at least 5 ascents. Near-duplicate hold sets are grouped by a hold-set fingerprint and splits are assigned by fingerprint (80/10/10 train/validation/test), so identical or near-identical hold sets never straddle splits. The resulting splits contain 131,621 training, 16,130 validation, and 16,276 test rows. Community grades drift slowly across snapshots—93.3% of Kilter rows were unchanged over a ~2.5-month check—so we use a single snapshot per split. Test sets for So iLL ($n=75$) and Touchstone ($n=33$) are small; we report them for completeness and avoid board-level conclusions from them alone.

### 3.3 Hold representation

For every placement we render a **96×96 clean hold patch** from the board's transparent set-layer artwork composited over neutral gray (RGB 115), using a fixed physical crop per board rather than normalizing each hold to a fixed size. Hold size is therefore visible in pixel extent. A silhouette mask is obtained by thresholding the difference from the neutral background; on Tension, this mask agrees with point-prompted SAM 3 [7] masks at IoU 0.931.

Each hold photograph $I_i$ is encoded by two frozen vision backbones:

- **DINOv2-small** [5] with an $8 \times 8$ patch-token grid (384-d);
- **DINOv3 ViT-S/16** [6] with a $7 \times 7$ patch-token grid, accessed through the `timm/vit_small_patch16_dinov3.lvd1689m` mirror (384-d).

For backbone $k$, the silhouette-weighted patch-token mean is

$$\bar{\mathbf{z}}^{(k)}_i = \frac{\sum_j M_{i,j}\,\mathbf{z}^{(k)}_{i,j}}{\sum_j M_{i,j} + \epsilon}, \qquad \mathbf{f}_i = [\bar{\mathbf{z}}^{(2)}_i;\,\bar{\mathbf{z}}^{(3)}_i] \in \mathbb{R}^{768},$$

where empty silhouette masks fall back to a uniform mean over all patch tokens. The concatenated 768-d descriptor is per-board z-normalized per dimension, compressed to 128 dimensions by PCA fitted on all eight boards (88.1% of variance), standardized once more per board, and projected linearly to a 32-d visual token embedding:

$$\mathbf{v}_i = \mathrm{PCA}_{128}\!\left(\frac{\mathbf{f}_i-\boldsymbol{\mu}_b}{\boldsymbol{\sigma}_b+\epsilon}\right), \qquad \mathbf{e}^{\mathrm{vis}}_i = W_v\,\mathrm{Norm}_b(\mathbf{v}_i) + \mathbf{b}_v \in \mathbb{R}^{32}.$$

For leave-one-board-out evaluation, the PCA basis is refitted without the target board. The PCA transform used by the released model is included in the release (`pca128_hybrid.npz`).

A 3-d hold-scale descriptor enters through a zero-initialized FiLM path rather than concatenation:

$$\mathbf{s}_i = \left[\frac{\log(\max(d_i,0.2))-1.5}{0.5},\; c_i,\; e_i\right] \in \mathbb{R}^{3},$$

where $d_i$ is the silhouette's equivalent diameter in inches, $c_i$ is the fraction of the silhouette touching the patch border, and $e_i$ flags an empty mask. The FiLM MLP $f_\phi:\mathbb{R}^3\to\mathbb{R}^{2d}$ has architecture $3\to32\to2d$ with a GELU nonlinearity and zero-initialized output layer. Its modulation is applied to every hold token after token projection, as described next.

![Figure 2: Vision-only method and set-transformer pipeline.](docs/figures/paper_fig2_method.png)

**Figure 2: Vision-only method and set-transformer pipeline.** A real Kilter hold patch (left) is encoded by frozen DINOv2-small and DINOv3 ViT-S/16 mask-pooled features (768-d), per-board normalized, reduced by PCA-128 (88.1% variance), standardized, and projected to a 32-d visual embedding. This embedding is concatenated with six geometry features, role, a shared set embedding, and a mask flag; a zero-initialized hold-scale FiLM modulates each 128-d token. A 4-layer, 4-head set transformer (1.12 M parameters) with SwiGLU feed-forward blocks, attention residuals, `[CLS]` and a global token (wall angle and climb geometry) produces the difficulty prediction and an auxiliary 24-bin grade distribution. Placement-ID embeddings and board tokens are removed.

### 3.4 Set transformer and training

Each hold token combines six geometric features $\mathbf{g}_i \in \mathbb{R}^6$—wall coordinates $(x_i,y_i)$, distances to the nearest hold, nearest hand hold, and nearest foot hold, and normalized vertical rank within the climb—with a 16-d role embedding, an 8-d **shared** set embedding (two shared entries; no board token), a 1-d mask flag, and the 32-d visual embedding. After concatenation and LayerNorm,

$$\mathbf{e}_i = \mathrm{LN}\!\left([\mathbf{g}_i;\,E^{\mathrm{role}}_{r_i};\,E^{\mathrm{set}}_{s_i};\,m_i;\,\mathbf{e}^{\mathrm{vis}}_i]\right), \qquad \mathbf{x}^{(0)}_i = W_t\,\mathbf{e}_i,$$

and the hold-scale FiLM applies $[\gamma_i,\beta_i] = f_\phi(\mathbf{s}_i)$:

$$\mathbf{x}^{(0)}_i \leftarrow \mathbf{x}^{(0)}_i \odot (1+\gamma_i) + \beta_i.$$

A learned `[CLS]` token and a global token are prepended to the hold tokens. The global token concatenates six climb-level features (number of holds, hands, and feet; bounding-box width and height; mean height) with a learned wall-angle embedding and a scaled angle scalar, followed by a linear projection. The wall angle is therefore an explicit input without a board-specific token.

The sequence is processed by four transformer layers with model dimension $d=128$, four attention heads, pre-LayerNorm multi-head self-attention [1], SwiGLU feed-forward blocks [8], dropout 0.1, embedding LayerNorm, and attention residuals. Writing block outputs as $\mathbf{h}^{(0)},\dots,\mathbf{h}^{(4)}$ with $\mathbf{h}^{(0)}$ the input sequence, block $\ell$ computes

$$\tilde{\mathbf{h}}^{(\ell)} = \sum_{j=0}^{\ell-1} \alpha^{(\ell)}_j \mathbf{h}^{(j)}, \quad \boldsymbol{\alpha}^{(\ell)} = \mathrm{softmax}(\mathbf{w}^{(\ell)}),$$

$$\mathbf{h}^{(\ell)} = \tilde{\mathbf{h}}^{(\ell)} + \mathbf{a}^{(\ell)} + \mathrm{FFN}\!\left(\mathrm{LN}(\tilde{\mathbf{h}}^{(\ell)} + \mathbf{a}^{(\ell)})\right), \qquad \mathbf{a}^{(\ell)} = \mathrm{MHSA}(\mathrm{LN}(\tilde{\mathbf{h}}^{(\ell)})).$$

The pooled representation concatenates the final `[CLS]` token with the mean of valid hold tokens and feeds a shared prediction head. The head applies an MLP to the pooled representation and outputs a scalar difficulty $\hat y$ and 24 grade-bin logits $\hat{\mathbf{p}}$. Training minimizes

$$\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N} w_i \left[\mathrm{SmoothL1}_{\beta=1}(\hat y_i, y_i) + 0.3\,\mathrm{CE}(\hat{\mathbf{p}}_i, g_i)\right], \qquad w_i \propto \sqrt{\log(1 + a_i)},$$

normalized to mean 1, where $a_i$ is the ascent count and $g_i$ is the discrete grade bin. SmoothL1 [11] provides a robust regression loss; the auxiliary grade classification supplies a 24-bin distribution signal. The full model has **1.12 M parameters**.

We initialize the encoder from an in-house soft-target masked-hold MLM pretraining run on Kilter v2 climbs (12 epochs; `ckpt/mlm_soft_v2.pt`), then train jointly on all eight boards for 15 epochs with batch size 512, AdamW [10] (`lr = 5e-4`, weight decay 0.01), seed 0, and the loss above. Checkpoints are selected by validation MAE. The released model uses seed 0 and the settings in `release/config.json`.

### 3.5 Evaluation and board-offset calibration

**In-domain test.** We report per-board test MAE, exact-V accuracy, and $\pm 1$-V accuracy on fingerprint-grouped test splits using the released eight-board model. A V-grade prediction is obtained by rounding the continuous prediction to a grade ID in $[10,33]$ and applying the board grade table.

**Leave-one-board-out (LOO).** For each target board $b$, we refit PCA-128 without $b$, train a model on the other seven boards with the same recipe and seed 0, and evaluate zero-shot on the test rows of $b$. The target board's labels and hold catalog are never used in training. The target board's hold photographs are required and are treated as inputs, not labels.

**Board-offset calibration.** At test time on an unseen board, we estimate a single additive offset from $k$ randomly selected labeled climbs of the target board's training split:

$$\hat b_k = \frac{1}{k}\sum_{j=1}^{k}\big(\hat f(\mathbf{x}_j) - y_j\big), \qquad \hat y_{\mathrm{cal}} = \hat f(\mathbf{x}) - \hat b_k.$$

No model weights change and no retraining is performed. We average test MAE over 30 random draws of $k$ reference climbs per target board and report the mean over the eight LOO targets. We also report an **oracle bias** correction (subtracting the true test-set mean residual) as a diagnostic; this upper bound is not deployable because it uses test labels.

## 4. Experiments

### 4.1 Setup

All numbers use release v1.0.0 checkpoint settings (`release/config.json`) and the single snapshot described in Section 3.2. Unless stated otherwise, LOO results use seed 0; multi-seed checks are reported in Section 4.6. The mean-predictor baseline predicts the target board's training-split mean difficulty and is a label-using reference without climb features. Metrics are grade-ID MAE (lower is better), exact-V accuracy, and $\pm 1$-V accuracy (higher is better), with V-grade conversions via each board's grade table. Figure 3 summarizes the three main evaluations; Tables 1–3 give exact values.

![Figure 3: Main results: in-domain test, leave-one-board-out transfer, and new-wall calibration.](docs/figures/paper_fig3_results.png)

**Figure 3: Main results.** **(A)** In-domain test MAE of the released eight-board model per board; hatched bars mark small test sets (So iLL $n=75$, Touchstone $n=33$); the dashed line is the unweighted mean 1.25. **(B)** Leave-one-board-out transfer per target board: gray circles are the target-split mean predictor, amber circles are zero-shot predictions, and green circles are predictions after subtracting one scalar offset estimated from 20 reference grades. Shaded rows have test $n<300$. **(C)** Mean test MAE across all eight LOO targets as a function of the number of labeled climbs $k$ used to estimate the board offset (log-spaced x-axis); the red dashed line is the oracle bias correction (1.98) and the amber dotted line is zero-shot (2.60). The $k=20$ point is 2.03. Mean $\pm 1$-V accuracy over the eight targets rises from 56.9% at $k=0$ to 68.1% at $k=20$ (oracle 69.0%).

### 4.2 In-domain results

**Table 1: In-domain test performance of the released eight-board model.** Placements and usable climbs are dataset counts; test rows are fingerprint-grouped held-out rows. MAE is in grade-ID units; exact-V and $\pm 1$-V accuracy use the board grade table.

| Board | Placements | Usable climbs | Test rows | Test MAE ↓ | Exact V ↑ | ±1 V ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Kilter Board Original | 692 | 94,987 | 9,556 | **1.287** | 40.5% | 84.3% |
| Tension TB1 (layout 9) | 303 | 26,691 | 2,576 | **1.258** | 43.7% | 85.3% |
| Tension TB2 Mirror (layout 10) | 690 | 17,602 | 1,703 | **1.118** | 44.5% | 86.2% |
| Tension TB2 Spray (layout 11) | 690 | 13,837 | 1,356 | **1.172** | 41.3% | 84.8% |
| Decoy | 458 | 3,066 | 291 | **1.209** | 45.7% | 87.3% |
| Grasshopper | 466 | 7,055 | 686 | **1.037** | 49.3% | 91.4% |
| So iLL | 340 | 445 | 75 | **1.143** | 46.7% | 88.0% |
| Touchstone | 648 | 344 | 33 | **1.788** | 33.3% | 81.8% |

The unweighted eight-board mean is **1.251 MAE** (Figure 3A). The lowest board MAE is Grasshopper (1.037; 91.4% within $\pm 1$ V-grade) and the highest is Touchstone (1.788), whose test set has only 33 rows and is correspondingly noisy; So iLL's 75-row test set is also small. For context, an earlier board-specific Kilter model evaluated on a refreshed snapshot reached 1.308 MAE; the released vision-only model reaches 1.287 on its held-out Kilter test split. This is not a controlled architecture comparison across identical runs, but it shows that removing placement-ID embeddings and board tokens does not prevent competitive in-domain accuracy on Kilter while making cross-board evaluation possible.

### 4.3 Leave-one-board-out zero-shot transfer

**Table 2: Leave-one-board-out zero-shot and board-offset-calibrated transfer.** For each target board, the model and PCA transform are trained/fitted without that board. Columns report test $n$, target-split mean-predictor MAE, raw zero-shot MAE and $\pm 1$-V accuracy, and test MAE and $\pm 1$-V accuracy after estimating one additive board offset from 20 reference grades.

| Target board | Test $n$ | Mean baseline | Zero-shot MAE ↓ | Zero-shot ±1 V ↑ | +20 ref. grades MAE ↓ | +20 ref. grades ±1 V ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Kilter | 9,556 | 3.720 | **2.360** | 58.4% | 2.105 | 64.4% |
| Tension TB1 | 2,576 | 3.485 | **2.946** | 50.5% | 2.608 | 57.2% |
| Tension TB2 Mirror | 1,703 | 3.913 | **2.131** | 63.1% | 1.912 | 68.5% |
| Tension TB2 Spray | 1,356 | 3.854 | **1.760** | 71.2% | 1.760 | 71.2% |
| Decoy | 291 | 3.295 | **3.259** | 44.0% | 2.336 | 58.1% |
| Grasshopper | 686 | 3.100 | **1.936** | 72.3% | 1.725 | 76.0% |
| So iLL | 75 | 2.087 | 2.854 | 53.3% | 1.831 | 76.1% |
| Touchstone | 33 | 3.175 | 3.568 | 42.4% | 1.957 | 73.3% |

Averaged over the **five targets with test $n \geq 300$** (Kilter, Tension TB1, TB2 Mirror, TB2 Spray, Grasshopper), zero-shot MAE is **2.227** versus **3.615** for the target-split mean predictor, and **2.022** after 20 reference grades. Across all eight targets—including the two tiny test sets—the mean is **2.602** zero-shot and **2.029** after 20 reference grades. Raw zero-shot $\pm 1$-V accuracy averages 56.9% across the eight targets and rises to **68.1%** with 20 reference grades (oracle bias correction: 69.0%, Section 4.4).

The pattern is consistent across boards (Figure 3B). Zero-shot predictions correlate strongly with true grades (Pearson $r=0.61$–$0.88$ across targets), but their means are shifted by a board-dependent bias: for example, around $+1.2$ grade IDs on Grasshopper, $+2.8$ on Decoy, and $+3.6$ on Touchstone. This is why raw zero-shot MAE is modest on some boards even though ranking is informative. After subtracting the scalar offset, residual errors remain largest on Tension TB1 and Decoy, indicating some genuine feature or geometry mismatch beyond a board-level scale shift. So iLL and Touchstone have small test sets (75 and 33 rows), and their raw/calibrated differences should not be overinterpreted; Decoy (291 rows) is a difficult mid-sized target despite nearly matching the mean baseline zero-shot.

### 4.4 New-wall calibration

**Table 3: Label cost of calibrating an unseen wall.** Mean test MAE over the eight leave-one-board-out targets after estimating one additive board offset from $k$ randomly selected labeled climbs on the target board (mean over 30 draws per target). Oracle bias subtracts the true test-set mean residual.

| Reference grades $k$ | 0 | 5 | 10 | **20** | 50 | 100 | Oracle bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean test MAE ↓ | 2.602 | 2.199 | 2.092 | **2.029** | 2.004 | 1.997 | 1.984 |

A small number of reference grades goes a long way: $k=10$ already reaches 2.092 MAE and $k=20$ reaches 2.029, within 0.045 of the 1.984 oracle bias correction (Figure 3C). For a new indoor wall, the practical deployment recipe is therefore: use the vision-only model zero-shot for ranking and relative difficulty, then collect roughly 10–20 community-graded climbs on that wall to estimate a single additive offset. No retraining or architecture change is needed. At $k=20$, the offset also raises mean $\pm 1$-V accuracy from 56.9% to 68.1%, approaching the 69.0% oracle bias result.

### 4.5 Diagnostics, ablations, and negative results

We probe the frozen hold representation and the release model's residuals to understand what the model uses and what does not explain the remaining error. Table 4 summarizes the main diagnostics.

**Table 4: Feature and residual diagnostics.** Probes use the eight-board placements and a single snapshot; numbers are descriptive, not new performance claims.

| Probe | Result | Reading |
|---|---|---|
| Board identity kNN from frozen visual features | accuracy 0.89–0.92 (majority 0.161) | strong board/appearance correlation |
| Linear color readout ($R^2$) | 0.46–0.65 | color is highly board-correlated |
| Vertical wall position readout ($R^2$) | 0.24–0.28 | position is partly encoded |
| DINOv2 CLS predicts log hold diameter | CV $R^2$ 0.97–0.99 | frozen features already capture hold size |
| Hold size vs. Kilter difficulty | Pearson $r=-0.28$ | larger holds tend to be easier |
| 4-way hold-orientation probe (grouped by hold) | DINOv2 68.98%, DINOv3 70.37% (chance 25%) | orientation is encoded, not rotation-invariant |
| Same-hold cosine after 90° rotation | 1.00 → 0.563 (DINOv2), 0.683 (DINOv3) | features change substantially with rotation |
| 22 hand-crafted body-tension geometry features vs. release residuals | max $\lvert r\rvert=0.052$; ridge test gain $+0.0015$ MAE | layout summaries explain essentially nothing beyond the model |

These probes expose a real tension: board identity and color are strongly predictable from frozen visual features, yet removing color directions (grayscale, raw or whitened color-direction projection, ZCA, jitter averaging) did not improve calibrated LOO transfer. Color is thus correlated with board but also carries useful hold signal; simply erasing linear color directions is not the right invariance. Similarly, frozen DINO features already encode hold size and orientation, but the probe shows they are not rotation-invariant, and raw hold-size descriptors did not help on their own. The zero-initialized FiLM conditioning path is the mechanism that lets hold scale modulate the token representation without diluting appearance.

**Negative results.** The following variants were tested and did not improve calibrated leave-one-board-out transfer overall (documented with logs in `NOTES.md` and `REPORT.md` in the repository):

- **Placement-ID embeddings and board tokens.** They improve in-domain memorization on a known board but degrade unseen-board transfer; removing them is central to the released model.
- **Visual representation variants.** Grayscale patches, linear color-direction removal (raw or whitened), ZCA, color/brightness jitter averaging, DINOv3 alone (stronger in-domain, weaker cross-board), tight shape-normalized crops, raw hold-size features, surface-distance geometry for cross-board use, a wider visual projection, and visual-feature dropout did not improve calibrated LOO MAE overall.
- **Training variants.** Board-balanced sampling and board-centered labels did not improve calibrated LOO transfer overall.
- **Uncertainty calibration.** A heteroscedastic Laplace uncertainty head and split conformal intervals improved interval-coverage diagnostics, but the board-level offset dominated interval error; the released point model therefore does not claim calibrated uncertainty.

In short, the main ingredient for cross-board use is the combination of explicit geometry/roles/shared-set representation, mask-pooled frozen hold appearance, and a small board-level offset; more board-specific capacity or hand-crafted pair-distance features did not solve the residual mismatch.

### 4.6 Seed variance and uncertainty

The LOO numbers in Table 2 are single-seed (seed 0). To gauge sensitivity on the small LOO targets, we retrained with seeds 0, 1, and 2 and evaluated Grasshopper and Decoy using the PCA-128 + FiLM recipe. Raw zero-shot MAE varies noticeably: Grasshopper 1.82/1.98/2.43 and Decoy 3.25/3.62/3.93. Affine-calibrated MAE is much more stable: 1.63–1.72 on Grasshopper and 2.21–2.29 on Decoy. In-domain seed variance is small, so the release uses seed 0. These checks reinforce that raw zero-shot numbers on small targets should be read cautiously, whereas calibrated/ranking behaviour is considerably more reproducible. Split-conformal intervals improved interval coverage but did not change the conclusion that the per-board offset is the dominant error term; we therefore report point calibration and treat uncertainty quantification as future work.

### 4.7 Qualitative examples and error analysis

Figure 4 shows four real test climbs with their actual hold photographs and model outputs. Panel A is an in-domain Kilter test example (*warmshaw*, 10 holds, 40°) where the released model predicts the true grade exactly (6c+ / V5). Panels B–D are unseen-board LOO targets where the target board was held out entirely. On Tension TB1 (*Sensorium*, 10 holds, 40°), zero-shot over-grades 6a+ / V3 as 6b / V4, while a 1.68 grade-ID offset from 20 reference grades brings the prediction back to 6a+ / V3. On Decoy (*Crimpin n Crossin*, 12 holds, 40°), the raw prediction is 7b / V8 for a 6c+ / V5 climb, and the 2.73 grade-ID offset corrects it to 6c+ / V5. Panel D is a failure case on Grasshopper (*Slingblade*, 9 holds, 40°): the true grade is 7b+ / V8, zero-shot predicts 7a+ / V7, and after the 1.01 grade-ID offset the prediction is 7a / V6—still two V-grades low. This illustrates that calibration fixes the board scale but cannot correct a genuine ranking error on an atypical climb. These examples are illustrative, not a random sample; Tables 1–3 provide the aggregate evaluation.

![Figure 4: Qualitative test examples with real hold photographs and real model predictions.](docs/figures/paper_fig4_qualitative.png)

**Figure 4: Qualitative examples from held-out test rows.** **(A)** Kilter Board Original (in-domain): *warmshaw*, 10 holds, 40°, true and predicted 6c+ / V5. **(B)** Tension Board 1 (unseen): *Sensorium*, 10 holds, 40°, true 6a+ / V3; zero-shot 6b / V4; +20-reference-grade offset 6a+ / V3 (offset 1.68 grade IDs). **(C)** Decoy (unseen): *Crimpin n Crossin*, 12 holds, 40°, true 6c+ / V5; zero-shot 7b / V8; calibrated 6c+ / V5 (offset 2.73). **(D)** Grasshopper (unseen, failure case): *Slingblade*, 9 holds, 40°, true 7b+ / V8; zero-shot 7a+ / V7; calibrated 7a / V6 (offset 1.01) leaves a two-V-grade residual ranking error. Rings denote role: green start, blue hand, red finish, gray foot. Hold photographs are actual board artwork, enlarged for legibility; all grades and predictions are real model outputs from the released checkpoints.

## 5. Limitations

- **New-wall deployment needs a small anchor set.** Zero-shot rankings are useful, but absolute grades require a board-level offset estimated from roughly 10–20 reference grades. Without it, low-mean boards (e.g., Touchstone and Decoy) are systematically over-graded. The method is therefore not zero-label deployment.
- **Hold photographs are required.** The model needs image-backed hold catalogs. MoonBoard 2016 has a usable public climb split, but we did not have a public image-backed hold set in our pipeline, so it is not part of vision v1.
- **Small target boards are statistically weak.** So iLL (test $n=75$) and Touchstone ($n=33$) cannot support reliable board-level zero-shot estimates, and Decoy ($n=291$) is the hardest mid-sized target. Multi-seed calibrated metrics should accompany any future claims on small walls.
- **Frozen visual encoders and simple visual compression.** We use frozen DINOv2/DINOv3 features with PCA-128 and a linear 32-d projection. Trainable adapters/LoRA, grip-type supervision, multi-view consistency, and learned visual compression are promising next steps but were not part of the released model.
- **Uncertainty.** The per-board offset dominates interval error; split-conformal intervals improved coverage but did not remove the offset. The release does not make calibrated uncertainty guarantees.
- **Data and licenses.** Climb data, board catalogs, and images belong to their communities and are not redistributed. DINOv3 weights are accessed via the non-gated `timm/vit_small_patch16_dinov3.lvd1689m` mirror under the DINOv3 license; check the license before commercial use.

## 6. Conclusion

We studied whether a bouldering difficulty model can transfer from eight indoor boards to a wall it has never seen when board-specific identifiers and tokens are removed. A 1.12 M-parameter vision-only set transformer over unordered hold tokens with geometry, roles, shared set embeddings, frozen DINOv2 + DINOv3 hold appearances, hold-scale FiLM conditioning, and wall angle transfers usefully: zero-shot LOO MAE beats a target-split mean predictor, and raw predictions correlate strongly with true grades. The remaining error is predominantly a per-board grade-scale offset; 10–20 reference grades on a new wall calibrate one scalar offset and bring mean MAE close to oracle bias correction without retraining. The released model v1.0.0, code, PCA transform, metrics, and calibration tables make this recipe reproducible and provide a benchmark for future cross-wall difficulty prediction.

## Reproducibility, Data, and License

Code, released artifacts, and documentation are available at the [kilter-ml repository](https://github.com/Enter-tainer/kilter-ml) and the [v1.0.0 release](https://github.com/Enter-tainer/kilter-ml/releases/tag/v1.0.0). These links are included here for the review copy of the paper and should be anonymized or moved to supplementary material for double-blind submission.

The release contains the wrapped checkpoint `kilter-ml-vision-v1.pt` (6.5 MB; 1.12 M parameters), `config.json` (architecture, board order/offsets, feature pipeline, training settings), `metrics.json` (in-domain, LOO, calibration, and feature diagnostics), `pca128_hybrid.npz`, `loo_all_summary.csv`, and `unseen_calibration_summary.csv`. The repository also includes the data-preparation, feature-extraction, training, evaluation, and release scripts (`src/build_dataset.py`, `src/build_board.py`, `src/build_cross.py`, `src/dino_mask_feats.py`, `src/dino3_feats.py`, `src/release_features.py`, `src/hold_size_features.py`, `src/mix_train.py`, `src/calibrate_unseen.py`, `src/build_release.py`), and the figure-generation scripts under `scripts/`. Climb data, board catalogs, and images are not redistributed; they are obtained from public Boardsesh snapshots [20] and board catalogs/artwork via BoardLib/Boardsesh [21]. Code is MIT-licensed (`LICENSE`). DINOv2 weights are accessed through Hugging Face (`facebook/dinov2-small`) and DINOv3 weights through the `timm/vit_small_patch16_dinov3.lvd1689m` mirror under the DINOv3 license. We thank the Kilter, Tension, Decoy, Grasshopper, So iLL, and Touchstone communities, as well as the Boardsesh, BoardLib, DINOv2/DINOv3, and Hugging Face teams.

## References

1. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin. Attention Is All You Need. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.
2. M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Póczos, R. Salakhutdinov, and A. Smola. Deep Sets. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.
3. J. Lee, Y. Lee, J. Kim, A. Kosiorek, S. Choi, and Y. W. Teh. Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks. In *International Conference on Machine Learning (ICML)*, PMLR 97:3744–3753, 2019.
4. A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, and N. Houlsby. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. In *International Conference on Learning Representations (ICLR)*, 2021.
5. M. Oquab, T. Darcet, T. Moutakanni, H. Vo, M. Szafraniec, V. Khalidov, P. Fernandez, D. Haziza, F. Massa, A. El-Nouby, et al. DINOv2: Learning Robust Visual Features without Supervision. *Transactions on Machine Learning Research (TMLR)*, 2024. arXiv:2304.07193.
6. O. Siméoni, H. V. Vo, M. Seitzer, F. Baldassarre, M. Oquab, C. Jose, V. Khalidov, M. Szafraniec, S. Yi, M. Ramamonjisoa, et al. DINOv3. arXiv:2508.10104, 2025.
7. N. Carion, L. Gustafson, Y.-T. Hu, S. Debnath, R. Hu, D. Suris, C. Ryali, K. V. Alwala, H. Khedr, A. Huang, et al. SAM 3: Segment Anything with Concepts. arXiv:2511.16719, 2026.
8. N. Shazeer. GLU Variants Improve Transformer. arXiv:2002.05202, 2020.
9. E. Perez, F. Strub, H. de Vries, V. Dumoulin, and A. Courville. FiLM: Visual Reasoning with a General Conditioning Layer. In *AAAI Conference on Artificial Intelligence*, 2018.
10. I. Loshchilov and F. Hutter. Decoupled Weight Decay Regularization. In *International Conference on Learning Representations (ICLR)*, 2019.
11. R. Girshick. Fast R-CNN. In *IEEE International Conference on Computer Vision (ICCV)*, 2015.
12. I. Gulrajani and D. Lopez-Paz. In Search of Lost Domain Generalization. In *International Conference on Learning Representations (ICLR)*, 2021. arXiv:2007.01434.
13. S. Ben-David, J. Blitzer, K. Crammer, A. Kulesza, F. Pereira, and J. W. Vaughan. A theory of learning from different domains. *Machine Learning*, 79(1–2):151–175, 2010.
14. A. N. Angelopoulos and S. Bates. Conformal Prediction: A Gentle Introduction. *Foundations and Trends in Machine Learning*, 16(4):494–591, 2023. arXiv:2107.07511.
15. K. Onishi, Y. Uranishi, C. Liu, P. Ratsamee, M. Higashida, G. Yamamoto, and H. Takemura. Automatic Bouldering Grade Estimation based on Hold Difficulty and Arrangement. *Transactions of the Virtual Reality Society of Japan (TVRSJ)*, 27(4):331–340, 2022. DOI: 10.18974/tvrsj.27.4_331.
16. M. A. Patricio, N. Granados, J. M. Molina, and A. Berlanga. Classification of the difficulty of a climbing route using the transformation of representation spaces and cascading classifier ensemble (CCE). *Engineering Applications of Artificial Intelligence*, 138:109359, 2024. DOI: 10.1016/j.engappai.2024.109359.
17. B. O'Mara and M. S. Mahmud. Addressing grading bias in rock climbing: machine and deep learning approaches. *Frontiers in Sports and Active Living*, 6:1512010, 2025. DOI: 10.3389/fspor.2024.1512010.
18. M. Andric, I. Ivanova, and F. Ricci. Climbing Route Difficulty Grade Prediction and Explanation. In *IEEE/WIC/ACM International Conference on Web Intelligence (WI-IAT '21)*, 2021. DOI: 10.1145/3486622.3493932.
19. P. Dharma and T. Fushimi. Meta-learning-Based Integration of Set Encoder Outputs for MoonBoard Difficulty Estimation. *Machine Learning*, 115(6), 2026. DOI: 10.1007/s10994-026-07089-9.
20. Boardsesh contributors. Boardsesh: open-source LED climbing board platform and public board-snapshot dataset. GitHub repository, https://github.com/boardsesh/boardsesh (accessed 2026).
21. BoardLib contributors. BoardLib: utilities for interacting with climbing board APIs. GitHub repository, https://github.com/lemeryfertitta/BoardLib (accessed 2026).
