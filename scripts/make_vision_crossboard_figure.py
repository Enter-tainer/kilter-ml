"""Cross-board unseen-hold OOD summary figure + JSON (data from src/vision_train.py seed-0 runs)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BOARDS = {
    'Kilter': dict(n_places=692, unseen=28, n_seen=6171, n_ood=3385,
                   pid=(1.4959, 1.4570), pid_vis=(1.4947, 1.4335), vis=(1.4688, 1.3984), img_note='641/692 holds have images'),
    'Tension TB1': dict(n_places=303, unseen=12, n_seen=1385, n_ood=1191,
                        pid=(1.7188, 2.6236), pid_vis=(1.7145, 1.7694), vis=(1.6779, 1.7589), img_note='alpha-CC patches'),
    'Tension TB2 Mirror': dict(n_places=690, unseen=28, n_seen=1070, n_ood=633,
                              pid=(1.6148, 1.7860), pid_vis=(1.6467, 1.7143), vis=(1.5937, 1.6720)),
    'Tension TB2 Spray': dict(n_places=690, unseen=28, n_seen=882, n_ood=474,
                             pid=(1.8373, 1.9480), pid_vis=(1.6592, 1.7337), vis=(1.6462, 1.7015)),
    'Decoy': dict(n_places=458, unseen=18, n_seen=170, n_ood=121,
                  pid=(1.7592, 1.9813), pid_vis=(1.5898, 1.6268), vis=(1.4528, 1.5259)),
    'Grasshopper': dict(n_places=466, unseen=19, n_seen=406, n_ood=280,
                        pid=(1.4399, 1.4515), pid_vis=(1.3010, 1.2094), vis=(1.3945, 1.2023)),
    'So iLL (tiny)': dict(n_places=340, unseen=14, n_seen=53, n_ood=22,
                          pid=(1.5114, 1.1710), pid_vis=(1.7440, 1.6107), vis=(1.3943, 1.9111), tiny=True),
    'Touchstone (tiny)': dict(n_places=648, unseen=26, n_seen=19, n_ood=14,
                              pid=(3.1205, 1.9798), pid_vis=(3.1476, 2.5653), vis=(2.9929, 2.2710), tiny=True),
}

def main():
    out = {}
    for name, d in BOARDS.items():
        out[name] = dict(n_placements=d['n_places'], n_unseen=d['unseen'], n_test_seen=d['n_seen'],
                         n_test_ood=d['n_ood'],
                         pid=dict(seen=d['pid'][0], ood=d['pid'][1]),
                         pid_vis=dict(seen=d['pid_vis'][0], ood=d['pid_vis'][1]),
                         vis=dict(seen=d['vis'][0], ood=d['vis'][1]),
                         tiny=bool(d.get('tiny', False)), img_note=d.get('img_note', ''))
    (ROOT / 'results/cross_vision_ood_summary.json').write_text(json.dumps(out, indent=1))

    names = [n for n in BOARDS if not BOARDS[n].get('tiny')] + [n for n in BOARDS if BOARDS[n].get('tiny')]
    x = np.arange(len(names)); w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 3.8), dpi=160)
    for k, (key, label, col) in enumerate([('pid', 'pid only', '#4c72b0'), ('pid_vis', 'pid + vision', '#55a868'), ('vis', 'vision only', '#c44e52')]):
        vals = [BOARDS[n][key][1] for n in names]
        bars = ax.bar(x + (k - 1) * w, vals, w, label=label, color=col)
        for bb, n in zip(bars, names):
            if BOARDS[n].get('tiny'):
                bb.set_alpha(0.35)
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.03, f'{bb.get_height():.2f}', ha='center', fontsize=6.5, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel('test MAE on climbs with unseen holds (grade-id)')
    ax.set_title('Unseen-hold OOD generalization: pid embeddings vs DINOv2 hold-patch vision (seed 0; faded = tiny test set)', fontsize=9.5)
    ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.25); ax.set_ylim(0, 2.85)
    fig.tight_layout()
    fig.savefig(ROOT / 'docs/figures/fig_vision_crossboards.png', dpi=160, bbox_inches='tight')
    print('saved docs/figures/fig_vision_crossboards.png + results/cross_vision_ood_summary.json')

if __name__ == '__main__':
    main()
