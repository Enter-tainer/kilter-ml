import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

conv = lambda p: 100.0 * p
rel = json.load(open('release/metrics.json'))
final = rel['final_model_test']
cal = pd.read_csv('results/unseen_calibration_summary.csv').set_index('board')
base = pd.read_csv('results/baseline_v_metrics.csv').set_index('board')
order = ['kilter', 'tension9', 'tension10', 'tension11', 'decoy', 'grasshopper', 'soill', 'touchstone']
pretty = {'kilter': 'Kilter', 'tension9': 'Tension 1', 'tension10': 'TB2 Mirror', 'tension11': 'TB2 Spray',
          'decoy': 'Decoy', 'grasshopper': 'Grasshopper', 'soill': 'So iLL', 'touchstone': 'Touchstone'}
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))

# panel 1: in-domain accuracy within one V-grade
vals = [conv(final[b]['within1_v']) for b in order]
ax[0].bar(range(len(order)), vals, color='#2563eb')
ax[0].set_xticks(range(len(order))); ax[0].set_xticklabels([pretty[b] for b in order], rotation=30, ha='right')
ax[0].set_ylabel('% within ±1 V-grade'); ax[0].set_title('Seen boards: within ±1 V-grade')
ax[0].bar_label(ax[0].containers[0], fmt='%.0f%%', fontsize=8, padding=2)
ax[0].grid(alpha=.25, axis='y'); ax[0].set_ylim(0, 108)

# panel 2: LOO within ±1 V-grade: baseline vs zero-shot vs 20-reference-grade offset
x = np.arange(len(order)); w = 0.27
ax[1].bar(x - w, [conv(base.loc[b, 'baseline_within1_v']) for b in order], w, label='mean baseline', color='#9ca3af')
ax[1].bar(x, [conv(cal.loc[b, 'zero_within1_v']) for b in order], w, label='zero-shot', color='#f59e0b')
ax[1].bar(x + w, [conv(cal.loc[b, 'off_k20_within1_v']) for b in order], w, label='+20 ref grades', color='#16a34a')
ax[1].set_xticks(x); ax[1].set_xticklabels([pretty[b] for b in order], rotation=30, ha='right')
ax[1].set_ylabel('% within ±1 V-grade'); ax[1].set_title('Unseen boards: zero-shot vs 20 reference grades')
ax[1].legend(fontsize=8, loc='upper right'); ax[1].grid(alpha=.25, axis='y'); ax[1].set_ylim(0, 108)

# panel 3: calibration curve in accuracy-within-one-V-grade (mean across 8 boards)
ks = [0, 5, 10, 20, 50, 100]
accs = [conv(cal['zero_within1_v'].mean())] + [conv(cal[f'off_k{k}_within1_v'].mean()) for k in ks[1:]]
ax[2].plot(range(len(ks)), accs, marker='o', color='#7c3aed', label='offset from k reference grades')
ax[2].axhline(conv(cal['oracle_bias_within1_v'].mean()), ls='--', color='#dc2626', label='oracle board-offset correction')
ax[2].axhline(conv(cal['zero_within1_v'].mean()), ls=':', color='#f59e0b', label='zero-shot (no labels)')
ax[2].set_xticks(range(len(ks))); ax[2].set_xticklabels([str(k) for k in ks])
ax[2].set_xlabel('reference grades collected on the new wall (k)')
ax[2].set_ylabel('% within ±1 V-grade (mean of 8 LOO boards)')
ax[2].set_title('A few reference grades calibrate a new wall')
ax[2].set_ylim(50, 76); ax[2].legend(fontsize=8, loc='lower right'); ax[2].grid(alpha=.25)
for i, v in enumerate(accs):
    ax[2].annotate(f'{v:.1f}%', (i, v), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=7.5, color='#4c1d95')
fig.tight_layout()
fig.savefig('docs/figures/fig_release_v1.png', dpi=150)
print('saved docs/figures/fig_release_v1.png')
