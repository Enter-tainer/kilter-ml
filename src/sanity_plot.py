"""Render a grid of sample climbs (parsed coordinates) for visual sanity check."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'processed'

climbs = pd.read_parquet(OUT / 'climbs.parquet')
samples = pd.read_parquet(OUT / 'samples.parquet')
tok = np.load(OUT / 'tokens.npz')
off = tok['offsets']

u = samples[samples.usable == 1].copy()
rng = np.random.default_rng(7)
pick = u[u.angle == 40].sample(12, random_state=42)

colors = {0: '#19d35a', 1: '#33c7ff', 2: '#ff3bd4', 3: '#ffa31a'}
names = ['start', 'hand', 'finish', 'foot']
fig, axes = plt.subplots(3, 4, figsize=(14, 11))
for ax, (_, row) in zip(axes.ravel(), pick.iterrows()):
    ci = int(row.climb_idx)
    a, b = off[ci], off[ci + 1]
    x = tok['x_in'][a:b]; y = tok['y_in'][a:b]; r = tok['role'][a:b]
    ax.set_facecolor('#151515')
    for role in range(4):
        m = r == role
        ax.scatter(x[m], y[m], s=140 if role != 3 else 90,
                   c=colors[role], label=names[role],
                   edgecolors='white', linewidths=0.5, zorder=3 if role != 3 else 2)
    ax.set_xlim(-24, 168); ax.set_ylim(0, 180); ax.set_aspect('equal')
    ax.set_title(f"{row.climb_uuid[:8]} a{int(row.angle)}  grade {row.difficulty_average:.1f} "
                 f"{row.boulder_name}  asc={int(row.ascensionist_count)}", color='black', fontsize=8)
    ax.tick_params(labelsize=6)
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
fig.suptitle('Kilter layout 1 parsed holds (x,y in inches, 40 deg)', y=0.99)
fig.tight_layout(rect=[0, 0.04, 1, 0.97])
out = ROOT / 'reports' / 'sanity_climbs.png'
fig.savefig(out, dpi=125)
print('saved', out)
