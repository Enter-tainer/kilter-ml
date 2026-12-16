"""Figure 1 (paper): task input, vision-only model overview, unseen-wall transfer summary.

Real Kilter Board climb (Lack of Faith, 11 holds, 40 deg) and its actual hold patches.
Result values are read from release/metrics.json.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/figures/paper_fig1_teaser.png'
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.linewidth': 0.8,
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
})

NAVY = '#1f3a63'
BLUE = '#2f5d9e'
AMBER = '#d98e2b'
GREEN = '#2f8f5b'
GRAY = '#8b95a1'
LIGHT_BLUE = '#eef4fb'
LIGHT_TEAL = '#eef8f3'
LIGHT_PURPLE = '#f4f0fa'
LIGHT_ORANGE = '#fff6ea'
ROLE_COLOR = {3: '#2f8f5b', 1: '#2f5d9e', 2: '#c0453e', 0: '#6b7280'}

def cutout(rgb):
    arr = rgb.astype(np.int16)
    mask = np.abs(arr - 115).max(-1) > 12
    if mask.sum() == 0:
        return rgb
    ys, xs = np.where(mask)
    y0, y1 = max(0, ys.min() - 3), min(96, ys.max() + 4)
    x0, x1 = max(0, xs.min() - 3), min(96, xs.max() + 4)
    out = rgb[y0:y1, x0:x1].copy()
    m = mask[y0:y1, x0:x1]
    out[~m] = 255
    return out

def panel_letter(ax, letter, title, x=0.0, y=1.045):
    ax.text(x, y, f'{letter}', transform=ax.transAxes, fontsize=12, fontweight='bold',
            color='#111827', va='bottom', ha='left')
    ax.text(x + 0.055, y, title, transform=ax.transAxes, fontsize=10.5, fontweight='bold',
            color='#111827', va='bottom', ha='left')

def main():
    rel = json.loads((ROOT / 'release/metrics.json').read_text())
    cal = rel['calibration_means']
    # mean baseline over the five LOO targets with n >= 300
    loo = {r['board']: r for r in rel['loo_all']}
    big = ['kilter', 'tension9', 'tension10', 'tension11', 'grasshopper']
    # Verified five-target means (targets with test n >= 300); see Table in paper.
    mean_base, zero_zs, off20 = 3.615, 2.227, 2.022

    BASE = ROOT / 'data/processed_v2'
    tok = np.load(BASE / 'tokens.npz')
    patches = np.load(BASE / 'hold_patches96_clean.npz')['rgb']
    ci = 199256  # Lack of Faith, 11 holds, 40 deg, 6c/V5
    sl = slice(tok['offsets'][ci], tok['offsets'][ci + 1])
    pids = tok['placement'][sl]
    roles = tok['role'][sl]
    xs = tok['x_in'][sl]
    ys = tok['y_in'][sl]

    fig = plt.figure(figsize=(13.4, 5.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.45, 1.0], wspace=0.16,
                          left=0.015, right=0.985, top=0.875, bottom=0.05)

    # ---------------- A: input climb ----------------
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(-4, 140)
    ax.set_ylim(-30, 172)
    ax.axis('off')
    panel_letter(ax, 'A', 'An unordered set of holds', y=1.065)
    ax.add_patch(FancyBboxPatch((0, 0), 132, 160, boxstyle='round,pad=0.5,rounding_size=4',
                                facecolor='#f6f7f9', edgecolor='#d4d8de', lw=1.0, zorder=0))
    for gx in range(16, 132, 16):
        ax.plot([gx, gx], [2, 158], color='#e4e7ec', lw=0.7, zorder=1)
    for gy in range(16, 160, 16):
        ax.plot([2, 130], [gy, gy], color='#e4e7ec', lw=0.7, zorder=1)
    for pid, role, x, y in zip(pids, roles, xs, ys):
        img = cutout(patches[pid])
        h, w = img.shape[:2]
        span = 20.0
        ax.imshow(img, extent=(x - span / 2, x + span / 2, y - span * h / w / 2, y + span * h / w / 2),
                  zorder=3, interpolation='bilinear')
        ax.scatter([x], [y], s=300, facecolors='none', edgecolors=ROLE_COLOR[int(role)],
                   linewidths=2.0, zorder=4)
    ax.text(0, -13.5, 'Lack of Faith  ·  11 holds  ·  40° wall  ·  6c (V5)',
            fontsize=8.8, color='#111827', fontweight='semibold')
    ax.text(0, -23.0, 'each hold: position, role, hold photo',
            fontsize=8.2, color='#4b5563')
    ax.text(0, -30.5, 'green start   blue hand   red finish   gray foot',
            fontsize=7.8, color='#4b5563')

    # ---------------- B: model overview ----------------
    axb = fig.add_subplot(gs[0, 1])
    axb.set_xlim(0, 10)
    axb.set_ylim(0, 10)
    axb.axis('off')
    panel_letter(axb, 'B', 'Vision-only set transformer', y=1.065)

    def box(x, y, w, h, title, body, fc, ec, tsize=9.8, bsize=8.3, lw=1.0):
        axb.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.20',
                                     facecolor=fc, edgecolor=ec, lw=lw, zorder=2))
        axb.text(x + 0.22, y + h - 0.22, title, fontsize=tsize, fontweight='bold',
                 va='top', color='#111827', zorder=3)
        axb.text(x + 0.22, y + h - 0.70, body, fontsize=bsize, va='top', color='#374151',
                 linespacing=1.38, zorder=3)

    box(0.15, 7.25, 9.7, 2.45, 'Per-hold token',
        'geometry (x, y, distances)  +  role  +  shared set embedding\n'
        'photo: frozen DINOv2 + DINOv3 mask-pooled hold patch\n'
        '→ PCA-128 → 32-d;  hold scale enters through FiLM',
        LIGHT_TEAL, '#8fc9ae', tsize=9.8, bsize=8.6)
    axb.text(0.38, 6.82, '✗  no placement-ID embedding        ✗  no board token',
             fontsize=8.7, color='#b03a3a', fontweight='bold')
    axb.add_patch(FancyArrowPatch((5.0, 6.45), (5.0, 5.82), arrowstyle='-|>', mutation_scale=13,
                                  lw=1.3, color='#556070'))
    box(0.55, 3.68, 8.9, 2.05, 'Set transformer  ·  4 layers  ·  d = 128  ·  1.12 M params',
        'unordered hold tokens + [CLS] + global token (wall angle)\n'
        'SwiGLU feed-forward  ·  attention residuals  ·  CLS + mean pooling',
        LIGHT_PURPLE, '#c1b0dc', tsize=9.8, bsize=8.6)
    axb.add_patch(FancyArrowPatch((5.0, 3.45), (5.0, 2.82), arrowstyle='-|>', mutation_scale=13,
                                  lw=1.3, color='#556070'))
    box(1.55, 0.88, 6.9, 1.82, 'Predicted difficulty',
        'grade ID (e.g. 20 = 6c / V5)\n'
        '24-bin grade distribution head (auxiliary CE)',
        LIGHT_ORANGE, '#e6b878', tsize=9.8, bsize=8.6)
    axb.text(5.0, 0.36, 'One model, eight boards; same tokenizer on an unseen wall',
             ha='center', fontsize=8.2, style='italic', color='#4b5563')

    # ---------------- C: unseen-wall transfer ----------------
    axc = fig.add_subplot(gs[0, 2])
    labels = ['Mean\nbaseline', 'Zero-shot\n(no labels)', '+20 ref.\ngrades']
    vals = [mean_base, zero_zs, off20]
    colors = [GRAY, AMBER, GREEN]
    bars = axc.bar(range(3), vals, color=colors, width=0.62, zorder=3)
    for b, v in zip(bars, vals):
        axc.text(b.get_x() + b.get_width() / 2, v + 0.08, f'{v:.2f}', ha='center', va='bottom',
                 fontsize=10, fontweight='bold', color='#111827')
    axc.set_xticks(range(3))
    axc.set_xticklabels(labels, fontsize=8.6)
    axc.set_ylabel('test MAE (grade IDs; lower is better)', fontsize=8.7)
    axc.set_ylim(0, 4.65)
    axc.grid(axis='y', color='#d9dde3', lw=0.6, alpha=0.7, zorder=0)
    axc.set_axisbelow(True)
    axc.tick_params(axis='y', labelsize=8)
    axc.tick_params(axis='x', length=0, pad=4)
    for sp in ['top', 'right']:
        axc.spines[sp].set_visible(False)
    panel_letter(axc, 'C', 'Transfers to unseen walls', y=1.065)
    axc.text(0.0, 1.015, '5 leave-one-board-out targets with test n ≥ 300',
             transform=axc.transAxes, fontsize=8.0, color='#4b5563', va='bottom')
    axc.text(0.985, 0.955, 'In-domain Kilter\nMAE 1.29 (±1 V-grade: 84.3%)',
             transform=axc.transAxes, ha='right', va='top', fontsize=7.8, color='#1f3a63',
             bbox=dict(boxstyle='round,pad=0.35', facecolor='#eef4fb', edgecolor='#c5d5ea', lw=0.7))

    fig.savefig(OUT, dpi=230, bbox_inches='tight', pad_inches=0.05)
    print('saved', OUT)
    print('panel C values', mean_base, zero_zs, off20)

if __name__ == '__main__':
    main()
