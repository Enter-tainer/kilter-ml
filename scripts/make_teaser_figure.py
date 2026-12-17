"""Figure 1 teaser: task input, vision-only model, unseen-wall transfer summary."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

BASE = 'data/processed_v2/'
tok = np.load(BASE + 'tokens.npz')
patches = np.load(BASE + 'hold_patches96_clean.npz')['rgb']
ci = 199256  # 'Lack of Faith', 11 holds, 40°, 6c/V5
sl = slice(tok['offsets'][ci], tok['offsets'][ci + 1])
pids = tok['placement'][sl]; roles = tok['role'][sl]; xs = tok['x_in'][sl]; ys = tok['y_in'][sl]

def cutout(rgb):
    arr = rgb.astype(np.int16)
    mask = np.abs(arr - 115).max(-1) > 12
    if mask.sum() == 0:
        return rgb
    ys_, xs_ = np.where(mask)
    y0, y1 = max(0, ys_.min() - 3), min(96, ys_.max() + 4)
    x0, x1 = max(0, xs_.min() - 3), min(96, xs_.max() + 4)
    out = rgb[y0:y1, x0:x1].copy()
    m = mask[y0:y1, x0:x1]
    out[~m] = 255
    return out

fig = plt.figure(figsize=(16.8, 5.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.42, 1.08], wspace=0.22)
# ---------------- Panel A: input climb ----------------
ax = fig.add_subplot(gs[0, 0])
ax.set_title('A  Input: hold set + hold photos', loc='left', fontsize=12.0, fontweight='bold', pad=10)
ax.add_patch(FancyBboxPatch((2, 0), 132, 158, boxstyle='round,pad=1,rounding_size=5',
                            facecolor='#f3f4f6', edgecolor='#d1d5db', lw=1.2, zorder=0))
for gx in range(16, 132, 16):
    ax.plot([gx, gx], [4, 156], color='#e5e7eb', lw=0.7, zorder=1)
for gy in range(16, 156, 16):
    ax.plot([1, 135], [gy, gy], color='#e5e7eb', lw=0.7, zorder=1)
role_color = {3: '#16a34a', 1: '#2563eb', 2: '#dc2626', 0: '#6b7280'}
role_name = {3: 'start', 1: 'hand', 2: 'finish', 0: 'foot'}
for pid, role, x, y in zip(pids, roles, xs, ys):
    img = cutout(patches[pid])
    h, w = img.shape[:2]
    span = 19.0
    ax.imshow(img, extent=(x - span / 2, x + span / 2, y - span * h / w / 2, y + span * h / w / 2),
              zorder=3, interpolation='bilinear')
    ax.scatter([x], [y], s=260, facecolors='none', edgecolors=role_color[role], linewidths=2.0, zorder=4)
ax.set_xlim(-2, 138); ax.set_ylim(-16, 164); ax.axis('off')
ax.text(0, -8, 'position (x, y)  ·  role  ·  hold photo  ·  wall angle 40°',
        fontsize=8.7, color='#374151')
ax.text(0, -15, 'outline: green = start  ·  blue = hand  ·  red = finish  ·  gray = foot',
        fontsize=8.2, color='#374151')

# ---------------- Panel B: tokens & model ----------------
ax = fig.add_subplot(gs[0, 1])
ax.set_title('B  Vision-only model: no hold ID, no board token', loc='left', fontsize=12.0, fontweight='bold', pad=10)
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')

def box(x, y, w, h, title, body, fc='#eff6ff', ec='#93c5fd', tsize=9.5, bsize=8.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08,rounding_size=0.15',
                                facecolor=fc, edgecolor=ec, lw=1.1, zorder=2))
    ax.text(x + 0.18, y + h - 0.25, title, fontsize=tsize, fontweight='bold', va='top', color='#111827')
    ax.text(x + 0.18, y + h - 0.72, body, fontsize=bsize, va='top', color='#374151', linespacing=1.35)

box(0.1, 7.45, 9.8, 2.1, 'Per-hold token',
    'geometry (x, y, distances) + role + shared set id\n'
    'photo: DINOv2 + DINOv3 mask-pooled hold patches\n'
    '→ PCA-128 → 32-d;  hold scale via FiLM',
    fc='#f0fdf4', ec='#86efac', tsize=9.6, bsize=8.7)
ax.text(0.25, 6.95, '✗  no placement-ID embedding     ✗  no board token', fontsize=9.3,
        color='#b91c1c', fontweight='bold')
ax.add_patch(FancyArrowPatch((5.0, 6.62), (5.0, 6.02), arrowstyle='-|>', mutation_scale=14,
                             lw=1.4, color='#4b5563'))
box(0.6, 4.05, 8.8, 1.75, 'Set transformer  ·  4 layers, d=128  ·  1.12 M params',
    'unordered hold tokens + CLS/global tokens\n'
    'predicts difficulty from geometry + role + photo embedding',
    fc='#faf5ff', ec='#c4b5fd', tsize=9.6, bsize=8.7)
ax.add_patch(FancyArrowPatch((5.0, 3.85), (5.0, 3.05), arrowstyle='-|>', mutation_scale=14,
                             lw=1.4, color='#4b5563'))
box(2.0, 1.35, 6.0, 1.55, 'Predicted difficulty',
    'grade ID (e.g. 20 = 6c / V5)\n+ 24-bin grade distribution head',
    fc='#fff7ed', ec='#fdba74', tsize=9.8, bsize=8.7)
ax.text(5.0, 0.48, 'Same tokenizer & weights work on any board with hold photos',
        ha='center', fontsize=8.8, style='italic', color='#374151')

# ---------------- Panel C: unseen-board transfer ----------------
ax = fig.add_subplot(gs[0, 2])
ax.set_title('C  Transfers to walls it has never seen', loc='left', fontsize=12.0, fontweight='bold', pad=10)
labels = ['Mean\nbaseline', 'Zero-shot\n(no labels)', '+20 reference\ngrades']
vals = [42.1, 63.1, 67.46]
colors = ['#9ca3af', '#f59e0b', '#16a34a']
bars = ax.bar(range(3), vals, color=colors, width=0.62, zorder=2)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f'{v:.0f}%', ha='center', va='bottom',
            fontsize=11, fontweight='bold', color='#111827')
ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylabel('% of climbs within ±1 V-grade', fontsize=9.5)
ax.set_ylim(0, 112); ax.grid(axis='y', alpha=0.25, zorder=0)
ax.tick_params(axis='y', labelsize=8.5)
ax.text(0.0, 0.99, 'Unseen-wall leave-one-board-out targets with test n ≥ 300\n(mean of 5 boards; higher is better)',
        transform=ax.transAxes, fontsize=8.3, va='top', color='#4b5563')
fig.savefig('docs/figures/fig_teaser.png', dpi=170, bbox_inches='tight', facecolor='white')
print('saved docs/figures/fig_teaser.png')
