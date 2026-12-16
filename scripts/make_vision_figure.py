"""Figure: Tension hold patches (DINOv2 input) + unseen-hold OOD results for pid / pid+vis / vis."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
d = np.load(ROOT / 'data/cross/tension/processed/hold_patches96_clean.npz')
rgb = d['rgb']
fig = plt.figure(figsize=(10, 4.6), dpi=160)
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.35], hspace=0.35)
ax = fig.add_subplot(gs[0])
rng = np.random.default_rng(3); sel = rng.choice(len(rgb), 14, replace=False)
strip = np.concatenate([rgb[i] for i in sel], axis=1)
ax.imshow(strip); ax.set_axis_off()
ax.set_title('Tension Board 1 holds: 96x96 px crops from set-layer renders (DINOv2-small input)', fontsize=10)
ax2 = fig.add_subplot(gs[1])
modes = ['pid', 'pid+vis', 'vis']
seen = [1.7188, 1.7145, 1.6779]; ood = [2.6236, 1.7694, 1.7589]
x = np.arange(3); w = 0.36
b1 = ax2.bar(x - w / 2, seen, w, label='test climbs w/ seen holds only', color='#4c72b0')
b2 = ax2.bar(x + w / 2, ood, w, label='test climbs with unseen holds (OOD)', color='#dd8452')
for bars in (b1, b2):
    for bb in bars:
        ax2.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.03, f'{bb.get_height():.2f}', ha='center', fontsize=9)
ax2.set_xticks(x); ax2.set_xticklabels(['pid embeddings\n(baseline)', 'pid + vision', 'vision only'])
ax2.set_ylabel('test MAE (grade-id)'); ax2.set_ylim(0, 3.0)
ax2.set_title('Unseen-hold generalization on Tension (12/303 holds held out; 15 ep, seed 0)', fontsize=10)
ax2.legend(fontsize=8, loc='upper right')
ax2.grid(axis='y', alpha=0.25)
fig.tight_layout()
fig.savefig(ROOT / 'docs/figures/fig_vision_ood.png', dpi=160, bbox_inches='tight')
print('saved docs/figures/fig_vision_ood.png')
