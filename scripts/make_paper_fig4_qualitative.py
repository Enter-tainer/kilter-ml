"""Figure 4 (paper): qualitative test examples with real hold photographs and real predictions.

Panels:
A. Kilter Board Original, in-domain test split (released 8-board model).
B-D. Unseen-board leave-one-board-out targets (Tension TB1, Decoy, Grasshopper):
     zero-shot prediction and prediction after a single board-level offset
     calibrated from 20 reference grades (mean offset over 30 protocol draws).
Panel D is a failure case: offset calibration still leaves a 2 V-grade error.

By default the script recomputes all predictions from the released checkpoint and
the LOO checkpoints. For a fast re-render, pass --cache path/to/fig4_cache.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import binary_fill_holes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/figures/paper_fig4_qualitative.png'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
})

INK = '#111827'
MUTED = '#4b5563'
LINE = '#d8dde4'
BLUE = '#2f5d9e'
AMBER = '#c77c1e'
GREEN = '#2f8b57'
RED = '#b03a3a'
ROLE_COLOR = {3: '#2f8f5b', 1: '#2f5d9e', 2: '#c0453e', 0: '#6b7280'}
ROLE_NAME = {3: 'start', 1: 'hand', 2: 'finish', 0: 'foot'}

EXAMPLES = [
    dict(letter='A', board='kilter', display='Kilter Board Original',
         data_dir='data/processed_v2', ci=248900, angle=40,
         climb='warmshaw', mode='in_domain', n_holds=10),
    dict(letter='B', board='tension9', display='Tension Board 1 (layout 9)',
         data_dir='data/cross/tension/processed', ci=66687, angle=40,
         climb='Sensorium', mode='loo', n_holds=10),
    dict(letter='C', board='decoy', display='Decoy Board',
         data_dir='data/cross/decoy/processed', ci=5649, angle=40,
         climb='Crimpin n Crossin', mode='loo', n_holds=12),
    dict(letter='D', board='grasshopper', display='Grasshopper Board',
         data_dir='data/cross/grasshopper/processed', ci=339, angle=40,
         climb='Slingblade', mode='loo', n_holds=9),
]

# ---------------------------------------------------------------------------
# prediction computation (real checkpoints, no fabricated numbers)
# ---------------------------------------------------------------------------
def compute_predictions():
    import torch
    from torch.utils.data import DataLoader
    src = str(ROOT / 'src')
    if src not in sys.path:
        sys.path.insert(0, src)
    from dataset import KilterDataset
    from models import SetEncoder
    from mix_train import BoardDataset
    from calibrate_unseen import load_model, predict, NAMES, DIRS, PLACES, TOTAL

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = {}

    # A: released 8-board model on Kilter test split
    ck = torch.load(ROOT / 'release/kilter-ml-vision-v1.pt', map_location='cpu')
    sd = ck['enc']
    model = SetEncoder(
        dim=128, layers=4, heads=4, dropout=0.1, ff_mult=4,
        use_ids=False, pool='cls_mean', swiglu=True, emb_norm=True, attnres=True,
        use_mask_flag=True, cfeat_dim=6, n_placements=4287, n_sets=2,
        vision_table=sd['vis_table'], vis_proj_dim=32,
        hold_table=sd['hold_table'], hold_film=True,
    ).eval().to(dev)
    model.load_state_dict(sd)
    ex = EXAMPLES[0]
    ds = KilterDataset('test', 5, 'sqrtlog', data_dir=str(ROOT / ex['data_dir']))
    dl = DataLoader(ds, batch_size=512, collate_fn=KilterDataset.collate)
    P, Y, CI, A = [], [], [], []
    with torch.no_grad():
        for b in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            p, _, _ = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
            P.append(p.cpu().numpy()); Y.append(b['y'].cpu().numpy())
            CI.append(b['climb_idx'].cpu().numpy()); A.append(b['angle'].cpu().numpy())
    p = np.concatenate(P); y = np.concatenate(Y)
    ci = np.concatenate(CI); ang = np.concatenate(A)
    m = (ci == ex['ci']) & (ang == ex['angle'])
    assert m.sum() == 1, m.sum()
    out['A'] = dict(y=float(y[m][0]), pred=float(p[m][0]))

    # B-D: leave-one-board-out models
    for ex in EXAMPLES[1:]:
        name = ex['board']
        t = NAMES.index(name)
        d = DIRS[t]
        NP = TOTAL - PLACES[t]
        ckpt = ROOT / f'ckpt/mix_loo_{name}_pca128_s0.pt'
        model = load_model(t, ckpt, d, NP, f'vision_hybrid_pca128_loo{t}.npy').to(dev).eval()
        ds_tr = KilterDataset('train', 5, 'sqrtlog', data_dir=str(d))
        ds_te = KilterDataset('test', 5, 'sqrtlog', data_dir=str(d))
        p_tr, y_tr = predict(model, BoardDataset(ds_tr, NP, 0), dev)
        p_te, y_te = predict(model, BoardDataset(ds_te, NP, 0), dev)
        # mean scalar offset over 30 draws of 20 labeled reference climbs
        rng = np.random.default_rng(123)
        offs = []
        for _ in range(30):
            idx = rng.choice(len(y_tr), size=min(20, len(y_tr)), replace=False)
            offs.append(float(np.mean(p_tr[idx] - y_tr[idx])))
        off = float(np.mean(offs))
        m = (ds_te.climb_idx == ex['ci']) & (ds_te.angle == ex['angle'])
        assert m.sum() == 1, (name, m.sum())
        out[ex['letter']] = dict(y=float(y_te[m][0]), raw=float(p_te[m][0]), off=off)
    return out


# ---------------------------------------------------------------------------
# rendering helpers
# ---------------------------------------------------------------------------
def cutout_rgba(rgb, pad=2):
    arr = rgb.astype(np.int16)
    mask = np.abs(arr - 115).max(-1) > 12
    if mask.sum() == 0:
        return None
    mask = binary_fill_holes(mask)
    ys, xs = np.where(mask)
    y0, y1 = max(0, ys.min() - pad), min(96, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(96, xs.max() + pad + 1)
    sub = rgb[y0:y1, x0:x1]
    al = (mask[y0:y1, x0:x1].astype(np.float32) * 255).astype(np.uint8)
    return np.dstack([sub, al])


def grade_label(g, gmap):
    gid = int(np.clip(np.rint(g), 10, 33))
    name, v = gmap[gid]
    font = name.split('/')[0]
    return f'{font} / {v}  ·  {g:.1f}'


def draw_board(ax, ex, gmap):
    d = ROOT / ex['data_dir']
    tok = np.load(d / 'tokens.npz')
    patches = np.load(d / 'hold_patches96_clean.npz')['rgb']
    placements = pd.read_csv(d / 'placements.csv')
    ci = ex['ci']
    sl = slice(tok['offsets'][ci], tok['offsets'][ci + 1])
    pids = tok['placement'][sl]
    roles = tok['role'][sl]
    xs = tok['x_in'][sl]
    ys = tok['y_in'][sl]

    bx0, bx1 = float(placements.x.min()), float(placements.x.max())
    by0, by1 = float(placements.y.min()), float(placements.y.max())
    span = 18.5
    # keep a full hold patch inside the crop, even for holds at the wall edge
    mx = max(0.52 * span, 0.11 * (xs.max() - xs.min()))
    my = max(0.52 * span, 0.09 * (ys.max() - ys.min()))
    x0, x1 = float(xs.min() - mx), float(xs.max() + mx)
    y0, y1 = float(ys.min() - my), float(ys.max() + my)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect('equal')
    ax.axis('off')

    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor='#f6f7f9',
                           edgecolor='none', zorder=0))
    for gx in np.arange(np.floor(x0 / 16) * 16, x1 + 16, 16):
        if x0 <= gx <= x1:
            ax.plot([gx, gx], [y0, y1], color='#e3e7ec', lw=0.65, zorder=1)
    for gy in np.arange(np.floor(y0 / 16) * 16, y1 + 16, 16):
        if y0 <= gy <= y1:
            ax.plot([x0, x1], [gy, gy], color='#e3e7ec', lw=0.65, zorder=1)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor='none',
                           edgecolor='#d6dbe2', lw=0.9, zorder=2))

    for pid, role, x, y in zip(pids, roles, xs, ys):
        rgba = cutout_rgba(patches[int(pid)])
        if rgba is not None:
            h, w = rgba.shape[:2]
            ax.imshow(rgba, extent=(x - span / 2, x + span / 2,
                                    y - span * h / w / 2, y + span * h / w / 2),
                      zorder=3, interpolation='bilinear', aspect='auto')
        ax.scatter([x], [y], s=230, facecolors='none', edgecolors='white',
                   linewidths=3.0, alpha=0.75, zorder=4)
        ax.scatter([x], [y], s=230, facecolors='none', edgecolors=ROLE_COLOR[int(role)],
                   linewidths=1.8, zorder=5)


def draw_text(ax, ex, res, gmap):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    y = int(np.clip(np.rint(res['y']), 10, 33))
    name = gmap[y][0].split('/')[0]
    v = gmap[y][1]
    ax.text(0.0, 0.985, ex['letter'], fontsize=12.0, fontweight='bold', color=BLUE,
            va='top', ha='left')
    ax.text(0.075, 0.985, ex['display'], fontsize=10.2, fontweight='bold', color=INK,
            va='top', ha='left')
    sub = ('in-domain test split  ·  released 8-board model' if ex['mode'] == 'in_domain'
           else 'unseen board  ·  leave-one-board-out model')
    ax.text(0.0, 0.895, sub, fontsize=8.05, color=MUTED, va='top', ha='left')
    ax.text(0.0, 0.815, f'“{ex["climb"]}”', fontsize=9.6, fontweight='semibold',
            color=INK, va='top', ha='left')
    ax.text(0.0, 0.750, f'{ex["n_holds"]} holds  ·  {int(ex["angle"])}° wall',
            fontsize=8.2, color=MUTED, va='top', ha='left')
    ax.plot([0, 1], [0.690, 0.690], color=LINE, lw=0.8)

    def row(yy, label, value, color=INK, bold=True):
        ax.text(0.0, yy, label, fontsize=8.3, color=MUTED, va='center', ha='left')
        ax.text(1.0, yy, value, fontsize=9.05, color=color,
                fontweight='bold' if bold else 'normal', va='center', ha='right')

    if ex['mode'] == 'in_domain':
        err = res['pred'] - res['y']
        row(0.585, 'True grade', grade_label(res['y'], gmap), INK)
        row(0.445, 'Model prediction', grade_label(res['pred'], gmap), BLUE)
        row(0.315, 'Error', f'{abs(err):.2f} grade IDs (exact V-grade)', GREEN)
        ax.text(0.0, 0.145, 'Released v1.0.0 weights  ·  fingerprint-grouped test split',
                fontsize=7.65, color=MUTED, va='top')
        ax.text(0.0, 0.075, 'No placement-ID embedding, no board token.',
                fontsize=7.65, color=MUTED, va='top', style='italic')
    else:
        raw_err = res['raw'] - res['y']
        cal = res['raw'] - res['off']
        cal_err = cal - res['y']
        row(0.585, 'True grade', grade_label(res['y'], gmap), INK)
        row(0.455, 'Zero-shot', grade_label(res['raw'], gmap), AMBER)
        row(0.325, '+20 ref. offset', grade_label(cal, gmap), GREEN)
        if ex['letter'] == 'D':
            note = f'Offset −{res["off"]:.2f} grade IDs; residual error {cal_err:+.2f} (2 V-grades).'
            ax.text(0.0, 0.165, note, fontsize=7.8, color=RED, fontweight='semibold', va='top')
            ax.text(0.0, 0.095, 'Failure case: board scale is corrected, ranking error remains.',
                    fontsize=7.6, color=MUTED, va='top', style='italic')
        else:
            note = f'Offset −{res["off"]:.2f} grade IDs; calibrated error {cal_err:+.2f}.'
            ax.text(0.0, 0.165, note, fontsize=7.8, color=GREEN, va='top')
            ax.text(0.0, 0.095, 'One scalar offset, no retraining.', fontsize=7.65,
                    color=MUTED, va='top', style='italic')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='', help='optional JSON cache of example predictions')
    args = ap.parse_args()
    if args.cache and Path(args.cache).exists():
        preds = json.loads(Path(args.cache).read_text())
        print('loaded prediction cache', args.cache)
    else:
        preds = compute_predictions()
        print('computed predictions:', json.dumps(preds, indent=1))
    g = pd.read_csv(ROOT / 'data/processed_v2/difficulty_grades.csv')
    gmap = {int(r.difficulty): (r.boulder_name, r.v_grade) for _, r in g.iterrows()}

    fig = plt.figure(figsize=(14.0, 7.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[0.82, 1.28, 0.82, 1.28],
                          wspace=0.04, hspace=0.28, left=0.014, right=0.986,
                          top=0.985, bottom=0.062)
    cells = [(0, 0), (0, 2), (1, 0), (1, 2)]
    for ex, (r, c) in zip(EXAMPLES, cells):
        axb = fig.add_subplot(gs[r, c])
        draw_board(axb, ex, gmap)
        axt = fig.add_subplot(gs[r, c + 1])
        draw_text(axt, ex, preds[ex['letter']], gmap)

    fig.text(0.5, 0.022,
             'Role rings: green = start  ·  blue = hand  ·  red = finish  ·  gray = foot. '
             'Hold photographs are actual board artwork; photos are enlarged for legibility. '
             'All grades and predictions are real model outputs from the released checkpoints.',
             ha='center', va='center', fontsize=7.85, color=MUTED)
    fig.savefig(OUT, dpi=230, bbox_inches='tight', pad_inches=0.04)
    print('saved', OUT)


if __name__ == '__main__':
    main()
