import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = 'results'
rel = json.load(open('release/metrics.json'))
final = rel['final_model_test']
loo = pd.read_csv('release/loo_all_summary.csv')
cal = pd.read_csv('release/unseen_calibration_summary.csv')
order = ['kilter', 'tension9', 'tension10', 'tension11', 'decoy', 'grasshopper', 'soill', 'touchstone']
pretty = {'kilter': 'Kilter', 'tension9': 'Tension 1', 'tension10': 'TB2 Mirror', 'tension11': 'TB2 Spray',
          'decoy': 'Decoy', 'grasshopper': 'Grasshopper', 'soill': 'So iLL', 'touchstone': 'Touchstone'}
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))

# panel 1: final model in-domain test MAE
vals = [final[b]['test_mae'] for b in order]
ax[0].bar(range(len(order)), vals, color='#2563eb')
ax[0].set_xticks(range(len(order))); ax[0].set_xticklabels([pretty[b] for b in order], rotation=30, ha='right')
ax[0].set_ylabel('test MAE (grade id)'); ax[0].set_title('Release model — in-domain test MAE')
ax[0].bar_label(ax[0].containers[0], fmt='%.2f', fontsize=8, padding=2)
ax[0].grid(alpha=.25, axis='y'); ax[0].set_ylim(0, 2.2)

# panel 2: LOO zero-shot vs mean baseline vs 20-label offset calibration
loo = loo.set_index('board').loc[order]
x = np.arange(len(order)); w = 0.27
ax[1].bar(x - w, loo['mean_baseline'], w, label='mean baseline', color='#9ca3af')
ax[1].bar(x, loo['zero_shot_mae'], w, label='zero-shot LOO', color='#f59e0b')
# compute mean k=20 offset from calibration CSV aligned to same boards
cal20 = [cal.loc[cal.board == b, 'off_k20'].values[0] for b in order]
ax[1].bar(x + w, cal20, w, label='+20 ref grades (offset)', color='#16a34a')
ax[1].set_xticks(x); ax[1].set_xticklabels([pretty[b] for b in order], rotation=30, ha='right')
ax[1].set_ylabel('MAE (grade id)'); ax[1].set_title('Leave-one-board-out: unseen-board zero-shot & offset calibration')
ax[1].legend(fontsize=8); ax[1].grid(alpha=.25, axis='y')

# panel 3: label calibration curve (mean across 8 boards)
ks = [0, 2, 5, 10, 20, 50, 100]
maes = [cal['zero_shot'].mean()] + [cal[f'off_k{k}'].mean() for k in ks[1:]]
ax[2].plot(range(len(ks)), maes, marker='o', color='#7c3aed', label='offset from k labeled climbs')
ax[2].axhline(cal['oracle_bias_corrected'].mean(), ls='--', color='#dc2626', label='oracle bias correction')
ax[2].axhline(cal['zero_shot'].mean(), ls=':', color='#f59e0b', label='zero-shot (no labels)')
ax[2].set_xticks(range(len(ks))); ax[2].set_xticklabels(['0'] + [str(k) for k in ks[1:]])
ax[2].set_xlabel('number of reference grades on new board (k)')
ax[2].set_ylabel('mean test MAE across 8 boards')
ax[2].set_title('New-wall calibration with a handful of reference grades')
ax[2].legend(fontsize=8); ax[2].grid(alpha=.25)
fig.tight_layout()
fig.savefig('docs/figures/fig_release_v1.png', dpi=150)
print('saved docs/figures/fig_release_v1.png')
