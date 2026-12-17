import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

cal = pd.read_csv('results/unseen_calibration_summary.csv').set_index('board')
base = pd.read_csv('results/baseline_v_metrics.csv').set_index('board')
pct = lambda x: 100.0 * x

fig, ax = plt.subplots(1, 2, figsize=(12.8, 5.0))

# Panel A: unseen wall, accuracy within one V-grade (5 boards with test n >= 300)
big = ['kilter', 'tension9', 'tension10', 'tension11', 'grasshopper']
vals = [
    pct(base.loc[big, 'baseline_within1_v'].mean()),
    pct(cal.loc[big, 'zero_within1_v'].mean()),
    pct(cal.loc[big, 'off_k20_within1_v'].mean()),
]
labels = ['Predict the\naverage grade', 'Model,\nzero-shot', 'Model + 20\nreference grades']
colors = ['#9ca3af', '#f59e0b', '#16a34a']
bars = ax[0].bar(range(3), vals, color=colors, width=0.58, zorder=2)
for b, v in zip(bars, vals):
    ax[0].text(b.get_x() + b.get_width() / 2, v + 1.8, f'{v:.0f}%', ha='center', va='bottom',
               fontsize=13, fontweight='bold', color='#111827')
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(labels, fontsize=10.5)
ax[0].set_ylim(0, 108)
ax[0].set_ylabel('Climbs within ±1 V-grade (%)', fontsize=11)
ax[0].set_title('On a wall it has never seen', loc='left', fontsize=13.5, fontweight='bold', pad=28)
ax[0].text(0.0, 1.015, 'Share of climbs whose predicted grade is within one V-grade of the real grade',
           transform=ax[0].transAxes, fontsize=9.2, color='#4b5563')
ax[0].grid(axis='y', alpha=0.25, zorder=0)
ax[0].text(0.02, 0.96, 'For reference: seen board (Kilter) = 84%',
           transform=ax[0].transAxes, fontsize=9.2, color='#1d4ed8', va='top',
           bbox=dict(boxstyle='round,pad=0.35', fc='#eff6ff', ec='#bfdbfe', lw=0.8))
ax[0].text(0.0, -0.25, 'Average of 5 held-out boards with test n ≥ 300. Higher is better.',
           transform=ax[0].transAxes, fontsize=8.6, color='#4b5563')

# Panel B: label calibration curve inside one V-grade (all 8 targets)
ks = [0, 5, 10, 20, 50, 100]
accs = [pct(cal['zero_within1_v'].mean())] + [pct(cal[f'off_k{k}_within1_v'].mean()) for k in ks[1:]]
oracle = pct(cal['oracle_bias_within1_v'].mean())
ax[1].plot(range(len(ks)), accs, marker='o', markersize=7, lw=2.2, color='#7c3aed',
           label='one offset from k reference grades', zorder=3)
ax[1].axhline(oracle, ls='--', color='#dc2626', lw=1.4, label=f'oracle board offset ({oracle:.0f}%)')
ax[1].axhline(accs[0], ls=':', color='#f59e0b', lw=1.4, label=f'zero-shot, no labels ({accs[0]:.0f}%)')
ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels([str(k) for k in ks], fontsize=10.5)
ax[1].set_xlabel('Number of graded climbs collected on the new wall', fontsize=11)
ax[1].set_ylabel('Climbs within ±1 V-grade (%)', fontsize=11)
ax[1].set_ylim(48, 75)
ax[1].set_title('A handful of example grades is enough', loc='left', fontsize=13.5, fontweight='bold', pad=28)
ax[1].text(0.0, 1.015, 'Each point adds k labeled climbs from the new wall and estimates one board-level offset',
           transform=ax[1].transAxes, fontsize=9.2, color='#4b5563')
ax[1].grid(alpha=0.25)
ax[1].legend(fontsize=8.6, loc='lower right', framealpha=0.95)
for i, v in enumerate(accs):
    ax[1].annotate(f'{v:.1f}%', (i, v), textcoords='offset points', xytext=(0, 9), ha='center',
                   fontsize=9.5 if i != 3 else 10.5, fontweight='bold' if i == 3 else 'normal', color='#4c1d95')
ax[1].annotate('20 grades ≈ oracle', xy=(3, accs[3]), xytext=(3.05, 61.0),
               fontsize=9.3, color='#166534',
               arrowprops=dict(arrowstyle='-|>', color='#16a34a', lw=1.3))
ax[1].text(0.0, -0.25, 'Average of all 8 held-out boards. No model weights change.',
           transform=ax[1].transAxes, fontsize=8.6, color='#4b5563')

fig.tight_layout(w_pad=3.0)
fig.savefig('docs/figures/fig_release_v1.png', dpi=160, bbox_inches='tight')
print('saved docs/figures/fig_release_v1.png')
