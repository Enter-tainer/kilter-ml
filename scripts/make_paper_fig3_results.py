"""Figure 3 (paper): in-domain results, leave-one-board-out transfer, and calibration curve.

All numbers read from release/metrics.json (or release CSVs).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/figures/paper_fig3_results.png'
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.linewidth': 0.8,
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
    'mathtext.fontset': 'dejavusans',
})

INK = '#111827'
MUTED = '#4b5563'
BLUE = '#2f5d9e'
AMBER = '#d08a22'
GREEN = '#2f8f5b'
GRAY = '#8b95a1'
GRID = '#dfe3e8'

ORDER = ['kilter', 'tension9', 'tension10', 'tension11', 'decoy', 'grasshopper', 'soill', 'touchstone']
PRETTY = {
    'kilter': 'Kilter Original',
    'tension9': 'Tension TB1',
    'tension10': 'TB2 Mirror',
    'tension11': 'TB2 Spray',
    'decoy': 'Decoy',
    'grasshopper': 'Grasshopper',
    'soill': 'So iLL*',
    'touchstone': 'Touchstone*',
}

def panel_letter(ax, letter, title, x=0.0, y=1.13):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.5, fontweight='bold',
            color=INK, va='bottom', ha='left')
    ax.text(x + 0.06, y, title, transform=ax.transAxes, fontsize=9.8, fontweight='bold',
            color=INK, va='bottom', ha='left')

def main():
    rel = json.loads((ROOT / 'release/metrics.json').read_text())
    fm = rel['final_model_test']
    loo = pd.read_csv(ROOT / 'release/loo_all_summary.csv').set_index('board').loc[ORDER]
    cal = pd.read_csv(ROOT / 'release/unseen_calibration_summary.csv').set_index('board').loc[ORDER]
    cm = rel['calibration_means']

    fig = plt.figure(figsize=(13.8, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.06, 1.42, 1.10], wspace=0.40,
                          left=0.075, right=0.985, top=0.855, bottom=0.155)

    # ---------------- Panel A: in-domain bars (horizontal) ----------------
    axa = fig.add_subplot(gs[0, 0])
    y = np.arange(len(ORDER))
    vals = [fm[b]['test_mae'] for b in ORDER]
    colors = [BLUE] * 6 + ['#7ea3cf', '#7ea3cf']
    bars = axa.barh(y, vals, color=colors, height=0.66, zorder=3)
    for b in bars[6:]:
        b.set_hatch('///'); b.set_edgecolor('white'); b.set_linewidth(0.0)
    for yi, v in zip(y, vals):
        axa.text(v + 0.035, yi, f'{v:.2f}', va='center', ha='left', fontsize=8.3,
                 color=INK, fontweight='semibold')
    axa.set_yticks(y)
    axa.set_yticklabels([PRETTY[b] for b in ORDER], fontsize=8.5)
    axa.invert_yaxis()
    mean_mae = np.mean(vals)
    axa.axvline(mean_mae, color='#4b5563', ls='--', lw=1.1, zorder=4)
    axa.text(mean_mae + 0.035, -0.86, f'mean {mean_mae:.2f}', fontsize=7.8, color='#374151',
             va='bottom', ha='left')
    axa.set_xlim(0, 2.02)
    axa.set_xlabel('test MAE (grade IDs; lower is better)', fontsize=8.6)
    axa.grid(axis='x', color=GRID, lw=0.6, zorder=0)
    axa.set_axisbelow(True)
    axa.tick_params(axis='x', labelsize=8.0)
    axa.tick_params(axis='y', length=0, pad=2)
    for sp in ['top', 'right']:
        axa.spines[sp].set_visible(False)
    panel_letter(axa, 'A', 'In-domain test (8-board model)')

    # ---------------- Panel B: LOO transfer (dumbbell) ----------------
    axb = fig.add_subplot(gs[0, 1])
    yb = np.arange(len(ORDER))
    base = loo['mean_baseline'].to_numpy()
    zs = cal['zero_shot'].to_numpy()
    off20 = cal['off_k20'].to_numpy()
    ns = cal['n_test'].to_numpy()
    # shaded bands for target boards with test n < 300 (Decoy 291, So iLL 75, Touchstone 33)
    axb.axhspan(3.55, 4.45, color='#f2f4f7', zorder=0)
    axb.axhspan(5.55, 7.45, color='#f2f4f7', zorder=0)
    for yi, b, z, c in zip(yb, base, zs, off20):
        axb.plot([b, z], [yi, yi], color='#cfd5dc', lw=1.2, zorder=2)
        axb.plot([b, c], [yi, yi], color='#b9dcc9', lw=1.2, zorder=2)
        axb.scatter([b], [yi], s=36, facecolor='white', edgecolor=GRAY, lw=1.2, zorder=4)
        axb.scatter([z], [yi], s=42, color=AMBER, edgecolor='white', lw=0.6, zorder=5)
        axb.scatter([c], [yi], s=42, color=GREEN, edgecolor='white', lw=0.6, zorder=5)
    axb.set_yticks(yb)
    axb.set_yticklabels([f'{PRETTY[b]}  (n={n:,})' for b, n in zip(ORDER, ns)], fontsize=8.0)
    axb.invert_yaxis()
    axb.set_xlim(0, 4.35)
    axb.set_xlabel('test MAE (grade IDs; lower is better)', fontsize=8.6)
    axb.grid(axis='x', color=GRID, lw=0.6, zorder=0)
    axb.set_axisbelow(True)
    axb.tick_params(axis='x', labelsize=8.0)
    axb.tick_params(axis='y', length=0, pad=2)
    for sp in ['top', 'right']:
        axb.spines[sp].set_visible(False)
    panel_letter(axb, 'B', 'Leave-one-board-out transfer', x=0.0, y=1.13)
    handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor='white',
               markeredgecolor=GRAY, markeredgewidth=1.2, markersize=6, label='mean baseline'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=AMBER,
               markeredgecolor='white', markersize=6, label='zero-shot'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=GREEN,
               markeredgecolor='white', markersize=6, label='+20 ref. grades'),
    ]
    axb.legend(handles=handles, loc='upper left', fontsize=7.4, frameon=True,
               framealpha=0.95, edgecolor='#d5dae1', borderpad=0.42, handletextpad=0.25,
               labelspacing=0.32, borderaxespad=0.35)

    # ---------------- Panel C: calibration curve ----------------
    axc = fig.add_subplot(gs[0, 2])
    ks = [0, 5, 10, 20, 50, 100]
    maes = [cal['zero_shot'].mean()] + [cal[f'off_k{k}'].mean() for k in ks[1:]]
    xs = np.log10(1 + np.array(ks))
    axc.plot(xs, maes, color='#6b4fa0', marker='o', ms=4.8, lw=1.6, zorder=4,
             label='offset from $k$ labeled climbs')
    axc.axhline(cm['oracle_bias_corrected'], color='#b03a3a', ls='--', lw=1.1, zorder=2,
                label=f"oracle bias {cm['oracle_bias_corrected']:.2f}")
    axc.axhline(cal['zero_shot'].mean(), color=AMBER, ls=':', lw=1.2, zorder=2)
    axc.set_ylim(1.92, 2.70)
    axc.set_xlim(-0.07, 2.10)
    axc.set_xticks(xs)
    axc.set_xticklabels(['0', '5', '10', '20', '50', '100'], fontsize=8.0)
    axc.set_xlabel('labeled climbs used to fit board offset ($k$; log spacing)', fontsize=8.2)
    axc.set_ylabel('mean test MAE over 8 boards', fontsize=8.3)
    axc.grid(color=GRID, lw=0.6, zorder=0)
    axc.set_axisbelow(True)
    axc.tick_params(axis='y', labelsize=8.0)
    for sp in ['top', 'right']:
        axc.spines[sp].set_visible(False)
    panel_letter(axc, 'C', 'New-wall calibration', x=0.0, y=1.13)
    # direct labels instead of a legend
    axc.text(0.03, cm['zero_shot'] + 0.018, 'zero-shot 2.60', fontsize=7.5, color=AMBER,
             va='bottom', ha='left')
    axc.text(2.07, cm['oracle_bias_corrected'] - 0.012, f"oracle bias {cm['oracle_bias_corrected']:.2f}",
             fontsize=7.5, color='#b03a3a', va='top', ha='right')
    axc.text(0.86, 2.44, 'offset from $k$ labeled climbs', fontsize=7.6, color='#6b4fa0',
             ha='left', va='bottom')
    # emphasize k=20
    x20, y20 = xs[3], maes[3]
    axc.scatter([x20], [y20], s=95, facecolors='none', edgecolors=GREEN, lw=1.4, zorder=6)
    axc.annotate(f'k=20: {y20:.2f}', xy=(x20, y20), xytext=(1.08, 2.28),
                 fontsize=8.2, color=GREEN, fontweight='semibold',
                 arrowprops=dict(arrowstyle='-', color=GREEN, lw=0.9), ha='left')
    axc.text(0.0, 2.685, 'mean over all 8 LOO targets', fontsize=7.4, color=MUTED,
             va='top', ha='left', style='italic')

    fig.savefig(OUT, dpi=230, bbox_inches='tight', pad_inches=0.05)
    print('saved', OUT)

if __name__ == '__main__':
    main()
