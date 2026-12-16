"""Figure 2 (paper): vision-only method pipeline diagram.

Real Kilter hold patch (placement 73) is shown as the input example.
The diagram distinguishes frozen visual encoders, PCA-128, per-hold token
assembly, hold-scale FiLM, the shared set transformer, and removed biases
(no placement-ID embedding, no board token).
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/figures/paper_fig2_method.png'
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'mathtext.fontset': 'dejavusans',
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
})

INK = '#111827'
MUTED = '#4b5563'
BLUE = '#2f5d9e'
GREEN = '#2f8f5b'
AMBER = '#c77c1e'
RED = '#b03a3a'
LIGHT_BLUE = '#eef4fb'
LIGHT_TEAL = '#eef8f3'
LIGHT_PURPLE = '#f4f0fa'
LIGHT_ORANGE = '#fff6ea'
LIGHT_RED = '#fdf1f1'
BORDER_BLUE = '#b9cbe4'
BORDER_TEAL = '#92c7af'
BORDER_PURPLE = '#c1b0dc'
BORDER_ORANGE = '#e6b878'
BORDER_RED = '#e2b3b3'

def box(ax, x, y, w, h, fc, ec, lw=1.0, ls='-', zorder=2, rounding=1.2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0.0,rounding_size={rounding}',
                       facecolor=fc, edgecolor=ec, lw=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    return p

def arrow(ax, p1, p2, color='#556070', lw=1.5, rad=0.0, style='-|>', ms=13, zorder=1):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                        connectionstyle=f'arc3,rad={rad}', zorder=zorder)
    ax.add_patch(a)

def main():
    BASE = ROOT / 'data/processed_v2'
    patches = np.load(BASE / 'hold_patches96_clean.npz')['rgb']
    patch = patches[73]
    mask = np.abs(patch.astype(np.int16) - 115).max(-1) > 12

    fig = plt.figure(figsize=(14.2, 7.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 142)
    ax.set_ylim(0, 77)
    ax.set_aspect('equal')
    ax.axis('off')

    # column headers
    for x, num, label in [(2.0, '1', 'Hold appearance and geometry'),
                          (45.7, '2', 'Per-hold token'),
                          (88.5, '3', 'Set transformer and prediction')]:
        ax.add_patch(plt.Circle((x + 1.5, 74.1), 1.45, facecolor=BLUE, edgecolor='none', zorder=3))
        ax.text(x + 1.5, 74.1, num, ha='center', va='center', fontsize=9.0,
                fontweight='bold', color='white', zorder=4)
        ax.text(x + 4.1, 74.1, label, ha='left', va='center', fontsize=10.6,
                fontweight='bold', color=INK, zorder=4)

    # ================= Column 1: inputs =================
    # A1: hold patch + mask
    box(ax, 2.0, 45.0, 39.0, 26.8, 'white', '#d5dae1', lw=0.9)
    ax.text(3.6, 69.5, 'Input hold placement', fontsize=9.6, fontweight='bold', color=INK, va='top')
    inset1 = ax.inset_axes([4.0, 50.8, 15.5, 15.5], transform=ax.transData)
    inset1.imshow(patch, interpolation='bilinear'); inset1.set_xticks([]); inset1.set_yticks([])
    for s in inset1.spines.values(): s.set_color('#c5cbd3'); s.set_linewidth(0.8)
    inset2 = ax.inset_axes([20.5, 50.8, 15.5, 15.5], transform=ax.transData)
    inset2.imshow(mask, cmap='Greys', vmin=0, vmax=1, interpolation='nearest')
    inset2.set_xticks([]); inset2.set_yticks([])
    for s in inset2.spines.values(): s.set_color('#c5cbd3'); s.set_linewidth(0.8)
    ax.text(11.75, 49.3, 'clean RGB patch', ha='center', fontsize=7.8, color=MUTED, va='top')
    ax.text(28.25, 49.3, 'silhouette mask', ha='center', fontsize=7.8, color=MUTED, va='top')
    ax.text(3.6, 46.4, '96×96 · neutral gray 115 · fixed physical crop',
            fontsize=7.75, color=MUTED, va='top')

    # A2: frozen vision encoders
    box(ax, 2.0, 20.8, 39.0, 21.6, LIGHT_TEAL, BORDER_TEAL, lw=1.0)
    ax.text(3.6, 40.6, 'Frozen vision encoders  (no fine-tuning)', fontsize=9.7,
            fontweight='bold', color=INK, va='top')
    ax.text(3.6, 37.7, 'DINOv2-small: 8×8 patch tokens, mask-pooled → 384-d',
            fontsize=8.25, color='#1f2937', va='top')
    ax.text(3.6, 35.1, 'DINOv3 ViT-S/16: 7×7 patch tokens, mask-pooled → 384-d',
            fontsize=8.25, color='#1f2937', va='top')
    ax.text(3.6, 32.3, 'concatenate 768-d → per-board z-normalize',
            fontsize=8.25, color='#1f2937', va='top')
    ax.text(3.6, 29.7, 'PCA-128 fit on 8 boards (88.1% variance) → per-board std',
            fontsize=8.25, color='#1f2937', va='top')
    ax.text(3.6, 27.1, 'linear projection → 32-d visual embedding',
            fontsize=8.25, color='#1f2937', va='top')
    ax.text(3.6, 23.7, 'mask-pooled: weighted mean of patch tokens inside silhouette',
            fontsize=7.75, color=MUTED, va='top', style='italic')

    # A3: non-visual inputs
    box(ax, 2.0, 1.8, 39.0, 16.6, LIGHT_BLUE, BORDER_BLUE, lw=1.0)
    ax.text(3.6, 16.9, 'Non-visual inputs (per hold)', fontsize=9.7,
            fontweight='bold', color=INK, va='top')
    ax.text(3.6, 13.9, '6-d geometry: (x, y), nearest hold / hand / foot, y-rank',
            fontsize=8.2, color='#1f2937', va='top')
    ax.text(3.6, 11.3, 'role 16-d  ·  shared set 8-d  ·  mask flag 1-d',
            fontsize=8.2, color='#1f2937', va='top')
    ax.text(3.6, 8.7, '3-d hold scale: log equiv. diameter, border clip, empty',
            fontsize=8.2, color='#1f2937', va='top')
    ax.text(3.6, 5.9, '→ zero-initialized FiLM MLP produces (γ, β)',
            fontsize=8.2, color='#1f2937', va='top')
    ax.text(3.6, 3.1, 'Placement IDs are never used as input.', fontsize=7.75, color=MUTED,
            va='top', style='italic')

    # arrows inside / out of column 1
    arrow(ax, (11.75, 48.6), (11.75, 43.0), color='#6b7280', lw=1.25, ms=11)
    arrow(ax, (41.0, 31.6), (45.3, 47.0), color=BLUE, lw=1.45, ms=12, rad=-0.10)
    arrow(ax, (41.0, 10.1), (45.3, 37.0), color=BLUE, lw=1.45, ms=12, rad=0.10)

    # ================= Column 2: token =================
    box(ax, 45.6, 26.0, 38.6, 45.8, 'white', '#cfd5dd', lw=0.9)
    ax.text(47.2, 69.7, 'Per-hold token  (unordered set)', fontsize=9.9,
            fontweight='bold', color=INK, va='top')

    # feature chips
    chips = [
        ('visual\n32-d', 11.0, '#dbeafe', '#93b4dd'),
        ('geom\n6-d', 5.6, '#e8f2ff', '#b4cbe6'),
        ('role\n16-d', 5.6, '#efe9fa', '#c3b0e0'),
        ('set\n8-d', 5.1, '#eef8f3', '#9ecbb5'),
        ('mask\n1-d', 5.1, '#f3f4f6', '#c8cdd5'),
    ]
    cx = 47.4
    for lab, w, fc, ec in chips:
        box(ax, cx, 59.8, w, 5.6, fc, ec, lw=0.8, rounding=0.8)
        ax.text(cx + w / 2, 62.6, lab, ha='center', va='center', fontsize=7.6,
                color='#1f2937', linespacing=1.08)
        cx += w + 0.75
    ax.text(47.2, 57.0, 'concatenate → LayerNorm → linear → 128-d token $x_i$',
            fontsize=8.55, color='#1f2937', va='top')
    ax.text(47.2, 54.1, 'geometry 6-d  ·  role 16-d  ·  shared set 8-d  ·  mask 1-d',
            fontsize=7.7, color=MUTED, va='top')

    # FiLM inner box
    box(ax, 47.4, 40.0, 35.0, 11.2, LIGHT_ORANGE, BORDER_ORANGE, lw=0.9, rounding=1.0)
    ax.text(48.8, 50.0, 'Hold-scale FiLM  (zero-initialized MLP)', fontsize=8.9,
            fontweight='bold', color=INK, va='top')
    ax.text(48.8, 47.2, r'$x_i \;\leftarrow\; x_i \odot (1 + \gamma_i) + \beta_i$',
            fontsize=9.7, color=INK, va='top')
    ax.text(48.8, 44.1, r'$[\gamma_i,\beta_i] = f_\phi(s_i), \quad s_i \in \mathbb{R}^3$',
            fontsize=8.8, color='#374151', va='top')
    ax.text(48.8, 41.5, 'modulates each hold token after token projection', fontsize=7.8,
            color=MUTED, va='top', style='italic')

    ax.text(47.2, 36.4, 'Geometry also enters the global token; wall angle is a learned embedding.',
            fontsize=7.8, color=MUTED, va='top')

    # red removed box
    box(ax, 45.6, 11.5, 38.6, 11.8, LIGHT_RED, BORDER_RED, lw=1.0)
    ax.text(47.2, 21.5, 'Removed inductive biases', fontsize=9.4, fontweight='bold',
            color=RED, va='top')
    ax.text(47.2, 18.3, '✗  placement-ID embedding          ✗  board token',
            fontsize=8.7, color=RED, fontweight='bold', va='top')
    ax.text(47.2, 15.1, 'Only a shared set embedding remains. The same tokenizer and',
            fontsize=7.9, color='#374151', va='top')
    ax.text(47.2, 12.8, 'weights apply to any indoor wall with hold photographs.',
            fontsize=7.9, color='#374151', va='top')

    # arrow token -> transformer
    arrow(ax, (84.4, 48.9), (88.2, 48.9), color=BLUE, lw=1.8, ms=14)
    ax.text(86.3, 50.6, 'tokens', fontsize=7.6, color=BLUE, ha='center', va='bottom')

    # ================= Column 3: transformer =================
    box(ax, 88.5, 4.0, 51.5, 67.8, 'white', '#cfd5dd', lw=0.9)
    ax.text(90.1, 69.7, 'Set Transformer  ·  4 layers  ·  d = 128  ·  4 heads',
            fontsize=9.95, fontweight='bold', color=INK, va='top')
    ax.text(90.1, 67.0, '1.12 M parameters total', fontsize=8.3, color=MUTED, va='top')

    # input token row
    box(ax, 90.1, 59.2, 48.0, 6.4, LIGHT_BLUE, BORDER_BLUE, lw=0.8, rounding=0.9)
    ax.text(91.5, 63.9, 'Unordered hold tokens  $x_1,\\ldots,x_m$', fontsize=8.5,
            color=INK, va='top', fontweight='semibold')
    ax.text(91.5, 61.4, '+  [CLS]  +  global token: wall angle, climb geometry',
            fontsize=8.4, color='#1f2937', va='top')
    arrow(ax, (114.0, 58.7), (114.0, 54.5), color='#6b7280', lw=1.3, ms=11)

    # transformer block stack
    box(ax, 90.1, 34.0, 48.0, 19.8, LIGHT_PURPLE, BORDER_PURPLE, lw=1.0, rounding=1.2)
    ax.text(91.6, 52.0, '× 4 transformer blocks', fontsize=9.3, fontweight='bold',
            color=INK, va='top')
    ax.text(91.6, 48.9, 'pre-LN multi-head self-attention  ·  4 heads  ·  pre-LN SwiGLU FFN',
            fontsize=8.3, color='#1f2937', va='top')
    ax.text(91.6, 46.1, 'attention residual: block input = softmax-weighted mix of previous outputs',
            fontsize=8.3, color='#1f2937', va='top')
    ax.text(91.6, 43.3, r'$h_i = \sum_{j \leq i} \alpha_{ij}\,\mathrm{block}_j(h_j),'
                         r'\quad \alpha_i = \mathrm{softmax}(w_i)$',
            fontsize=8.8, color=INK, va='top')
    ax.text(91.6, 39.2, 'dropout 0.1  ·  embedding LayerNorm  ·  padding mask',
            fontsize=8.0, color=MUTED, va='top')
    arrow(ax, (114.0, 33.5), (114.0, 29.8), color='#6b7280', lw=1.3, ms=11)

    # pooling and heads
    box(ax, 90.1, 19.2, 48.0, 9.9, LIGHT_TEAL, BORDER_TEAL, lw=0.9, rounding=1.0)
    ax.text(91.6, 27.8, 'Pooling  →  shared prediction head', fontsize=9.3,
            fontweight='bold', color=INK, va='top')
    ax.text(91.6, 24.9, 'CLS token  +  mean of valid hold tokens  →  MLP',
            fontsize=8.45, color='#1f2937', va='top')
    ax.text(91.6, 22.1, 'difficulty regression  +  24-bin grade classification head',
            fontsize=8.45, color='#1f2937', va='top')

    # output boxes
    box(ax, 90.1, 7.4, 22.5, 9.2, LIGHT_ORANGE, BORDER_ORANGE, lw=0.9, rounding=1.0)
    ax.text(101.35, 15.2, r'Difficulty $\hat{y}$', ha='center', fontsize=9.3,
            fontweight='bold', color=INK, va='top')
    ax.text(101.35, 12.0, 'continuous grade ID\n10–33; SmoothL1 (β = 1)', ha='center',
            fontsize=8.0, color='#374151', va='top')
    box(ax, 115.3, 7.4, 22.8, 9.2, LIGHT_ORANGE, BORDER_ORANGE, lw=0.9, rounding=1.0)
    ax.text(126.7, 15.2, 'Grade distribution', ha='center', fontsize=9.3,
            fontweight='bold', color=INK, va='top')
    ax.text(126.7, 12.0, '24 bins; cross-entropy\nauxiliary weight 0.3', ha='center',
            fontsize=8.0, color='#374151', va='top')
    arrow(ax, (101.35, 18.7), (101.35, 16.9), color='#6b7280', lw=1.2, ms=10)
    arrow(ax, (126.7, 18.7), (126.7, 16.9), color='#6b7280', lw=1.2, ms=10)

    # training footer
    ax.text(2.2, 0.35, 'Trained jointly on 8 boards: 164,027 cleaned climbs, 4,287 placements. '
                        'Auxiliary CE weight 0.3; sample weight √log(1 + ascents).',
            fontsize=7.9, color=MUTED, va='bottom')

    fig.savefig(OUT, dpi=230, bbox_inches='tight', pad_inches=0.05)
    print('saved', OUT)

if __name__ == '__main__':
    main()
