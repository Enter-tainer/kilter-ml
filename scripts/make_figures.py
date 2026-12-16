#!/usr/bin/env python
"""Generate all figures in docs/figures/ for the kilter-ml README.

Usage:
    python scripts/make_figures.py              # all figures
    python scripts/make_figures.py hero results_b demo method   # subset

Reads (read-only): data/processed/*, results/json/*.json, results/preds_final_s0.npz, ckpt/final_s0.pt
Requires: numpy, pandas, matplotlib, torch (only for the demo angle curve).
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'figures'
PROC = ROOT / 'data' / 'processed'
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- palette ----
INK = '#0f172a'
NAVY = '#1e3a8a'
BLUE = '#2563eb'
STEEL = '#3b82f6'
SKYB = '#7dd3fc'
LIGHTB = '#bae6fd'
SLATE = '#64748b'
MUTED = '#94a3b8'
GRID = '#e2e8f0'
TEAL = '#0d9488'
TEAL_D = '#0f766e'
AMBER = '#d97706'
ORANGE = '#ea580c'
ROSE = '#be185d'
ROLE_COLORS = {0: '#19d35a', 1: '#33c7ff', 2: '#ff3bd4', 3: '#ffa31a'}
ROLE_NAMES = ['Start', 'Hand', 'Finish', 'Foot']
DARK_BG = '#070b12'


def setup_style():
    plt.rcParams.update({
        'figure.dpi': 200, 'savefig.dpi': 200,
        'font.family': 'DejaVu Sans', 'font.size': 9.5,
        'axes.titlesize': 11.5, 'axes.titleweight': 'bold', 'axes.titlepad': 10,
        'axes.labelsize': 10, 'axes.labelpad': 6,
        'axes.edgecolor': '#cbd5e1', 'axes.linewidth': 0.8,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'grid.alpha': 0.9,
        'xtick.color': '#475569', 'ytick.color': '#475569',
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'xtick.major.size': 0, 'ytick.major.size': 0,
        'text.color': INK, 'axes.labelcolor': '#334155',
        'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'legend.fontsize': 9,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.12, 'savefig.facecolor': 'white',
        'mathtext.fontset': 'dejavusans',
    })


def panel_label(ax, letter, x=-0.075, y=1.075):
    ax.text(x, y, f'({letter})', transform=ax.transAxes, fontsize=12.5, fontweight='bold',
            va='top', ha='left', color=INK)


def save(fig, name):
    p = OUT / name
    fig.savefig(p, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f'wrote {p} ({p.stat().st_size/1024:.0f} KB)')


# ------------------------------------------------------------ data helpers ---
INCH = 0.0254
THETA = np.deg2rad(40.0)


def load_processed():
    import pandas as pd
    pl = pd.read_csv(PROC / 'placements.csv')
    tok = np.load(PROC / 'tokens.npz')
    climbs = pd.read_parquet(PROC / 'climbs.parquet')
    samples = pd.read_parquet(PROC / 'samples.parquet')
    return pl, tok, climbs, samples


def get_tokens(tok, ci):
    a, b = tok['offsets'][ci], tok['offsets'][ci + 1]
    return dict(x_in=tok['x_in'][a:b], y_in=tok['y_in'][a:b],
                role=tok['role'][a:b].astype(int), placement=tok['placement'][a:b].astype(int))


def test_row(preds, climb_idx, angle):
    m = (preds['test_climb_idx'] == climb_idx) & (preds['test_angle'] == angle)
    idx = np.where(m)[0]
    assert len(idx) == 1, (climb_idx, angle, len(idx))
    i = idx[0]
    return float(preds['test_pred'][i]), float(preds['test_y'][i])


def board_world(x_in, y_in, theta=THETA, normal_offset=0.0):
    """Map board inches to world metres: x across, depth=y*sin(theta), height=y*cos(theta)."""
    x = np.asarray(x_in, dtype=float) * INCH
    y = np.asarray(y_in, dtype=float) * INCH
    X = x
    Y = y * np.sin(theta)
    Z = y * np.cos(theta)
    if normal_offset:
        n = np.array([0.0, -np.cos(theta), np.sin(theta)])
        X = X + n[0] * normal_offset
        Y = Y + n[1] * normal_offset
        Z = Z + n[2] * normal_offset
    return X, Y, Z


# ------------------------------------------------------------------- HERO ----
def fig_hero():
    import os
    pl, tok, climbs, samples = load_processed()
    preds = np.load(ROOT / 'results' / 'preds_final_s0.npz')

    import os
    HERO_CLIMB = int(os.environ.get('HE_CLIMB', 91949))   # "Crab Walk", V5 @ 40°
    HERO_ANGLE = 40
    pred, y_true = test_row(preds, HERO_CLIMB, HERO_ANGLE)
    row = samples[(samples.climb_idx == HERO_CLIMB) & (samples.angle == HERO_ANGLE)].iloc[0]
    name = climbs.loc[climbs.climb_idx == HERO_CLIMB, 'name'].iloc[0]
    tk = get_tokens(tok, HERO_CLIMB)

    theta = THETA
    cth, sth = np.cos(theta), np.sin(theta)
    n_out = np.array([0.0, cth, -sth])        # wall normal pointing toward the climber (overhang: face looks down/toward +Y)
    t_up = np.array([0.0, sth, cth])          # up along the board

    # board extents (metres) from placement coordinates
    x0 = (pl.x.min() - 6) * INCH
    x1 = (pl.x.max() + 6) * INCH
    y0 = 0.0
    y1 = (pl.y.max() + 3) * INCH
    thick = 0.075

    fig = plt.figure(figsize=(14.6, 8.0), facecolor=DARK_BG)

    # ---- soft radial background gradient ----
    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg.set_axis_off()
    yy, xx = np.mgrid[0:400, 0:730]
    cx, cy = 320, 150
    rr = np.sqrt(((xx - cx) / 520.0) ** 2 + ((yy - cy) / 300.0) ** 2)
    v = np.clip(1.0 - rr * 0.85, 0, 1) ** 1.6
    rgb = np.zeros((400, 730, 3))
    for k, (c_in, c_out) in enumerate([(0.035, 0.012), (0.065, 0.020), (0.125, 0.036)]):
        rgb[..., k] = c_out + v * (c_in - c_out)
    bg.imshow(rgb, interpolation='bicubic', aspect='auto')

    ax = fig.add_axes([0.0, 0.02, 0.785, 0.86], projection='3d', zorder=2)
    ax.set_facecolor((0, 0, 0, 0))
    ax.computed_zorder = False
    ax.set_axis_off()

    # ---- wall face (shaded quads) ----
    nx, ny = 34, 30
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    Xg, Yg = np.meshgrid(xs, ys)
    WX = Xg
    WY = Yg * sth
    WZ = Yg * cth
    ax.plot_surface(WX, WY, WZ, rstride=1, cstride=1, linewidth=0, antialiased=True,
                    shade=False, zorder=1,
                    facecolors=wall_facecolors(xs, ys, x0, x1, y0, y1, nx, ny))

    # ---- board thickness / side faces ----
    def corner(xi, yi, depth=0.0):
        "front face corner, pushed back along -normal by depth"
        X, Y, Z = board_world(xi, yi)
        Y = Y - cth * depth
        Z = Z + sth * depth
        return (X, Y, Z)

    front = [corner(x0 / INCH, y0 / INCH), corner(x1 / INCH, y0 / INCH),
             corner(x1 / INCH, y1 / INCH), corner(x0 / INCH, y1 / INCH)]
    back = [corner(x0 / INCH, y0 / INCH, thick), corner(x1 / INCH, y0 / INCH, thick),
            corner(x1 / INCH, y1 / INCH, thick), corner(x0 / INCH, y1 / INCH, thick)]
    sides = [
        ([back[0], back[1], front[1], front[0]], '#0a0f18'),   # bottom
        ([back[1], back[2], front[2], front[1]], '#0e1420'),   # right
        ([back[2], back[3], front[3], front[2]], '#34455c'),   # top (catches light)
        ([back[3], back[0], front[0], front[3]], '#0e1420'),   # left
    ]
    for verts, col in sides:
        pc = Poly3DCollection([verts], facecolors=col, edgecolors='none', shade=False)
        pc.set_zorder(0)
        ax.add_collection3d(pc)

    # kickboard lip protruding toward the climber at the base of the wall
    fl = np.array(corner(x0 / INCH, y0 / INCH))
    fr = np.array(corner(x1 / INCH, y0 / INCH))
    kick = n_out * 0.34 - t_up * 0.17
    kfl, kfr = fl + kick, fr + kick
    pc = Poly3DCollection([[fl, fr, kfr, kfl]], facecolors='#3a4c64', edgecolors='none', shade=False)
    pc.set_zorder(5)
    ax.add_collection3d(pc)
    for p_, q_ in ((fl, kfl), (fr, kfr), (kfl, kfr)):
        ax.plot([p_[0], q_[0]], [p_[1], q_[1]], [p_[2], q_[2]], color='#7d8fa9', lw=1.4,
                zorder=5, alpha=0.85, solid_capstyle='round')

    # ---- kickboard band + outline ----
    yk = 0.3048  # 12 inch kickboard region
    for xx in (x0, x1):
        ax.plot([xx, xx], [yk * sth, yk * sth], [yk * cth, yk * cth], color='#5b6b82', lw=1.0,
                zorder=4, alpha=0.8)
    frame_col = '#7d8fa9'
    # slightly raised above the face so it never z-fights
    for p, q in [(front[0], front[1]), (front[1], front[2]), (front[2], front[3]),
                 (front[3], front[0])]:
        ax.plot([p[0] + n_out[0] * 0.003, q[0] + n_out[0] * 0.003],
                [p[1] + n_out[1] * 0.003, q[1] + n_out[1] * 0.003],
                [p[2] + n_out[2] * 0.003, q[2] + n_out[2] * 0.003],
                color=frame_col, lw=2.2, zorder=4, solid_capstyle='round', alpha=0.95)

    # ---- unlit holes: all 692 placements as dim dots ----
    hx, hy, hz = board_world(pl.x.values, pl.y.values)
    ax.scatter(hx + n_out[0] * 0.002, hy + n_out[1] * 0.002, hz + n_out[2] * 0.002,
               s=4.0, c='#05080e', alpha=0.9, linewidths=0, depthshade=False, zorder=2)

    # ---- soft glow disks on the wall for the lit climb ----
    ang = np.linspace(0, 2 * np.pi, 48)
    for xi, yi, role in zip(tk['x_in'], tk['y_in'], tk['role']):
        base = np.array(board_world(xi, yi)) + n_out * 0.004
        col = mcolors.to_rgb(ROLE_COLORS[role])
        for rad, alpha in ((0.46, 0.016), (0.39, 0.018), (0.32, 0.020), (0.26, 0.022),
                           (0.20, 0.025), (0.15, 0.028), (0.11, 0.030)):
            pts = base + rad * (np.cos(ang)[:, None] * np.array([1.0, 0, 0]) +
                                np.sin(ang)[:, None] * t_up)
            pc = Poly3DCollection([pts], facecolors=[(*col, alpha)], edgecolors='none')
            pc.set_zorder(3)
            ax.add_collection3d(pc)

    # ---- glowing hold spheres ----
    U, V = np.meshgrid(np.linspace(0, 2 * np.pi, 20), np.linspace(0, np.pi, 12))
    unit = np.stack([np.cos(U) * np.sin(V), np.sin(U) * np.sin(V), np.cos(V)], axis=-1)
    light = np.array([-0.38, 0.78, 0.50])
    light = light / np.linalg.norm(light)
    view = np.array([0.10, 0.94, 0.32])
    view = view / np.linalg.norm(view)
    half = (light + view)
    half = half / np.linalg.norm(half)

    radii = {0: 0.135, 1: 0.120, 2: 0.138, 3: 0.088}
    nvec = unit.reshape(-1, 3)
    diff = np.clip(nvec @ light, 0, 1)
    spec = np.clip(nvec @ half, 0, 1) ** 22
    rim = np.clip(nvec @ view, 0, 1)

    for xi, yi, role in zip(tk['x_in'], tk['y_in'], tk['role']):
        r = radii[role]
        cx, cy, cz = board_world(xi, yi, normal_offset=r * 0.62)
        base_rgb = np.array(mcolors.to_rgb(ROLE_COLORS[role]))
        inten = 0.34 + 0.78 * diff + 0.24 * rim
        rgb = base_rgb[None, :] * inten[:, None]
        rgb = rgb + (spec[:, None] ** 1.0) * 0.80 * np.array([1.0, 1.0, 1.0])
        rgb = np.clip(rgb, 0, 1).reshape(12, 20, 3)
        fc = np.concatenate([rgb, np.ones((12, 20, 1))], axis=-1)
        sx = cx + r * unit[..., 0]
        sy = cy + r * unit[..., 1]
        sz = cz + r * unit[..., 2]
        ax.plot_surface(sx, sy, sz, facecolors=fc, rstride=1, cstride=1, linewidth=0,
                        antialiased=True, shade=False, zorder=8)
        # soft bloom halo (2D markers in 3D)
        for s_, a_ in ((2200, 0.022), (1500, 0.026), (1000, 0.032), (650, 0.040),
                       (400, 0.050), (220, 0.060), (110, 0.070)):
            ax.scatter([cx], [cy], [cz], s=s_, c=ROLE_COLORS[role], alpha=a_,
                       linewidths=0, depthshade=False, zorder=9)

    # ---- 3D axes box: camera + limits ----
    import os
    ELEV = float(os.environ.get('HE_ELEV', 7))
    AZIM = float(os.environ.get('HE_AZIM', 54))
    ZOOM = float(os.environ.get('HE_ZOOM', 1.36))
    FOCAL = float(os.environ.get('HE_FOCAL', 0.45))
    ax.set_xlim(x0 - 0.05, x1 + 0.25)
    ax.set_ylim(-0.35, y1 * sth + 0.35)
    ax.set_zlim(-0.1, y1 * cth + 0.25)
    ax.set_box_aspect((x1 - x0 + 0.3, y1 * sth + 0.7, y1 * cth + 0.35), zoom=ZOOM)
    ax.view_init(elev=ELEV, azim=AZIM)
    try:
        ax.set_proj_type('persp', focal_length=FOCAL)
    except Exception:
        pass

    # ---- typography ----
    fig.text(0.035, 0.955, 'K I L T E R   B O A R D   ·   D I F F I C U L T Y   P R E D I C T I O N',
             fontsize=8.6, color='#5ec8f6', fontweight='bold', va='top')
    fig.text(0.033, 0.902, name, fontsize=25, color='white', fontweight='bold', va='top')
    fig.text(0.035, 0.822,
             f'{row.v_grade} at 40°  ·  predicted {pred:.1f}  ·  community average {y_true:.1f}  ({row.boulder_name})',
             fontsize=11.5, color='#c7d2e0', va='top')
    fig.text(0.035, 0.777, f'{len(tk["role"])} holds  ·  {int((tk["role"]==0).sum())} start  ·  '
             f'{int((tk["role"]==1).sum())} hand  ·  {int((tk["role"]==2).sum())} finish  ·  '
             f'{int((tk["role"]==3).sum())} foot',
             fontsize=9.3, color='#8296ad', va='top')

    # role legend bottom-left
    lx = 0.037
    for role in range(4):
        fig.text(lx, 0.070, '●', color=ROLE_COLORS[role], fontsize=11.5, va='center', ha='left')
        fig.text(lx + 0.0155, 0.070, ROLE_NAMES[role], color='#c7d2e0', fontsize=9.3,
                 va='center', ha='left')
        lx += 0.082
    fig.text(0.037, 0.036, 'real climb from the test split  ·  holds lit by role  ·  positions from layout-1 placements',
             color='#5d7088', fontsize=8.2, va='center')

    # ---- side-view inset ----
    ins = fig.add_axes([0.79, 0.155, 0.185, 0.57], zorder=3)
    ins.set_facecolor('none')
    ins.set_aspect('equal')
    ins.set_axis_off()
    L = y1
    Ytop, Ztop = L * sth, L * cth
    ins.plot([0, 0], [0, Ztop * 1.07], ls=(0, (3, 3)), color='#52657d', lw=0.9)
    ins.plot([-0.55, 1.2], [0, 0], color='#3a4a5f', lw=1.4)
    ins.plot([0, Ytop], [0, Ztop], color='#66788f', lw=6, solid_capstyle='round')
    ins.plot([0, Ytop], [0, Ztop], color='#c3cfdf', lw=1.2, solid_capstyle='round', alpha=0.85)
    n2 = np.array([cth, -sth])
    for xi, yi, role in zip(tk['x_in'], tk['y_in'], tk['role']):
        _, Y, Z = board_world(xi, yi)
        px, pz = Y + n2[0] * 0.055, Z + n2[1] * 0.055
        ins.scatter([px], [pz], s=62, c=ROLE_COLORS[role], edgecolors='none', zorder=5)
    # angle arc from vertical to board plane
    aa = np.linspace(np.pi / 2 - theta, np.pi / 2, 40)
    rad = 1.15
    ins.plot(rad * np.cos(aa), rad * np.sin(aa), color='#7dd3fc', lw=1.3)
    ins.text(0.10, rad * 0.80, '40°', color='#7dd3fc', fontsize=13, ha='left', va='center',
             fontweight='bold')
    ins.text(-0.22, Ztop * 0.55, 'vertical', color='#7d8ea5', fontsize=8.6, rotation=90,
             ha='right', va='center')
    ins.text(Ytop * 0.63 + 0.22, Ztop * 0.63 - 0.05, 'wall face', color='#c3cfdf', fontsize=8.8,
             rotation=90 - np.degrees(theta), ha='left', va='center')
    # climber stick figure on the face side (+Y) + note: top of wall leans toward climber = overhang
    cxm, czb = 1.95, 0.62
    ins.plot([cxm, cxm], [czb, czb + 0.50], color='#e2e8f0', lw=2.2, solid_capstyle='round')       # torso
    ins.plot([cxm, cxm - 0.24], [czb + 0.36, czb + 0.52], color='#e2e8f0', lw=1.6)                # arm to wall
    ins.plot([cxm, cxm + 0.14], [czb + 0.0, czb - 0.10], color='#e2e8f0', lw=1.6)                 # leg
    ins.plot([cxm, cxm - 0.16], [czb + 0.02, czb - 0.02], color='#e2e8f0', lw=1.6)                # leg
    ins.scatter([cxm], [czb + 0.61], s=46, c='#e2e8f0', zorder=6)                                 # head
    ins.text(cxm + 0.02, czb - 0.30, 'climber', color='#94a3b8', fontsize=8.2, ha='center', va='top')
    ins.annotate('overhang: top leans\ntoward the climber', xy=(1.60, 1.90), xytext=(0.45, 3.28),
                 color='#7dd3fc', fontsize=8.0, ha='left', va='center',
                 arrowprops=dict(arrowstyle='->', color='#7dd3fc', lw=0.9))
    ins.text(0.72, -0.24, 'side view', color='#8296ad', fontsize=8.6, ha='left', va='top')
    ins.set_xlim(-0.72, 3.45)
    ins.set_ylim(-0.42, 3.95)

    save(fig, 'fig_hero.png')


def wall_facecolors(xs, ys, x0, x1, y0, y1, nx, ny):
    uc = ((xs[:-1] + xs[1:]) / 2 - x0) / (x1 - x0)
    vc = ((ys[:-1] + ys[1:]) / 2 - y0) / (y1 - y0)
    U, V = np.meshgrid(uc, vc)
    # light from upper-left, ambient falloff toward lower-right
    glow = np.exp(-(((U - 0.24) / 0.52) ** 2 + ((V - 0.74) / 0.60) ** 2))
    f = np.clip(0.06 + 0.55 * glow + 0.26 * V + 0.10 * (1 - U), 0, 1)
    c0 = np.array([0.036, 0.055, 0.088])
    c1 = np.array([0.150, 0.205, 0.285])
    rgb = c0[None, None, :] + f[..., None] * (c1 - c0)[None, None, :]
    # subtle horizontal board seams
    seam = (np.abs(((V * ny) % 10.0) - 5.0) < 0.55) | (np.abs(((U * nx) % 12.0) - 6.0) < 0.55)
    rgb = rgb * (1.0 - 0.07 * seam[..., None])
    fc = np.concatenate([np.clip(rgb, 0, 1), np.ones((ny, nx, 1))], axis=-1)
    return fc


# --------------------------------------------------------- results Fig A -----
def _json_runs(prefix):
    import json
    fs = sorted((ROOT / 'results' / 'json').glob(f'{prefix}_s*.json'))
    return [json.load(open(f)) for f in fs]


def _tag_stats(tag):
    ds = _json_runs(tag)
    ns = [d for d in ds if d.get('test_mae') is not None]
    maes = np.array([d['test_mae'] for d in ns], dtype=float)
    return dict(n=len(ns), mae=float(maes.mean()) if len(ns) else np.nan,
                sd=float(maes.std(ddof=1)) if len(ns) > 1 else 0.0,
                params=float(np.mean([d.get('params', np.nan) for d in ns])) if ns else np.nan)


def fig_results_a():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4),
                                   gridspec_kw=dict(width_ratios=[1.34, 1.0], wspace=0.30))

    # documented means ± sample std (n=3 seeds) from REPORT.md / NOTES.md
    rows = [
        ('GBDT · 25 geometry features',      1.870, None,  '#94a3b8', False),
        ('SetEncoder · scratch',             1.509, 0.037, LIGHTB,    False),
        ('+ SwiGLU FFN',                     1.455, 0.013, SKYB,      False),
        ('+ AttnRes + emb-norm  (combo)',    1.450, 0.020, '#38bdf8', False),
        ('Best grid point · d192 × L4',      1.440, 0.002, '#64748b', False),
        ('+ hard 692-way MLM',               1.314, 0.005, TEAL,      False),
        ('+ soft-target MLM  (final)',       1.303, 0.004, AMBER,     True),
    ]
    y = np.arange(len(rows))[::-1]
    for yi, (label, mean, err, col, bold) in zip(y, rows):
        ax1.barh(yi, mean, height=0.64, color=col, edgecolor='white', linewidth=0.9, zorder=3)
        if err is not None:
            ax1.errorbar(mean, yi, xerr=err, fmt='none', ecolor='#334155', elinewidth=1.5,
                         capsize=3.5, capthick=1.5, zorder=4)
        txt = f'{mean:.3f}' + (f' ± {err:.3f}' if err is not None else '')
        ax1.text(mean + (err or 0) + 0.022, yi, txt, va='center', ha='left', fontsize=9.4,
                 fontweight='bold' if bold else 'normal', color=INK)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=9.6)
    for tl, r in zip(ax1.get_yticklabels(), rows):
        if r[4]:
            tl.set_fontweight('bold')
    ax1.set_xlim(1.0, 2.06)
    ax1.set_ylim(-0.65, len(rows) - 0.35)
    ax1.set_xlabel('Test MAE (Kilter difficulty id, lower is better)')
    ax1.set_title('Progression and ablations', loc='left', pad=16)
    ax1.grid(axis='y', visible=False)
    ax1.tick_params(axis='y', length=0)
    ax1.annotate('−0.147 MAE\nfrom pretraining', xy=(1.335, 0.02), xytext=(1.60, 1.30),
                 fontsize=8.6, color='#475569', ha='center', va='bottom',
                 arrowprops=dict(arrowstyle='-|>', color='#94a3b8', lw=1.1,
                                 connectionstyle='arc3,rad=-0.25'))
    ax1.text(0.995, -0.115, 'bars: mean ± std over seeds; single runs shown without bars',
             transform=ax1.transAxes, ha='right', va='top', fontsize=8.0, color='#64748b')
    panel_label(ax1, 'a', x=-0.335, y=1.084)

    # ---- panel b: scale grid ----
    layer_style = {2: ('#93c5fd', 'L2', 6), 4: (BLUE, 'L4', 7), 6: ('#0f172a', 'L6', 6)}
    for L in (2, 4, 6):
        col, lab, ms = layer_style[L]
        xs, ys, es = [], [], []
        for d in (64, 128, 192, 256):
            st = _tag_stats(f'g_d{d}_L{L}')
            xs.append(st['params'] / 1e6)
            ys.append(st['mae'])
            es.append(st['sd'])
        order = np.argsort(xs)
        xs = np.array(xs)[order]; ys = np.array(ys)[order]; es = np.array(es)[order]
        ax2.plot(xs, ys, color=col, lw=1.3, alpha=0.85, zorder=2)
        ax2.errorbar(xs, ys, yerr=es, fmt='o', ms=ms, color=col, ecolor=col,
                     elinewidth=1.1, capsize=2, mfc=col, mec='white', mew=0.7, zorder=4,
                     label=f'{lab} (scratch)')
    ax2.set_xscale('log')
    ax2.set_xticks([0.2, 0.5, 1, 2, 4, 8])
    ax2.set_xticklabels(['0.2', '0.5', '1', '2', '4', '8'])
    ax2.minorticks_off()
    ax2.set_xlim(0.15, 8.6)
    ax2.set_ylim(1.26, 1.555)
    ax2.set_yticks(np.arange(1.30, 1.56, 0.05))
    ax2.set_xlabel('Parameters (millions)')
    ax2.set_ylabel('Test MAE (Kilter difficulty id)')
    ax2.set_title('Scale: width × depth, then pretraining', loc='left', pad=16)

    # best scratch grid point
    ax2.scatter([2.5012], [1.4395], s=120, facecolors='none', edgecolors='#0f172a',
                linewidths=1.3, zorder=5)
    ax2.annotate('best scratch\nd192 × L4 · 1.440', xy=(2.56, 1.4445), xytext=(3.85, 1.505),
                 fontsize=8.4, color='#334155', ha='center', va='bottom',
                 arrowprops=dict(arrowstyle='-', color='#64748b', lw=0.9))

    # final pretrained model
    fin = _tag_stats('ft_mlmsoft_d128_L4')
    fx, fy, fe = fin['params'] / 1e6, fin['mae'], fin['sd']
    ax2.plot([0.16, 0.72], [fy, fy], color=AMBER, lw=1.0, ls=(0, (3, 2)), alpha=0.75, zorder=1)
    ax2.errorbar([fx], [fy], yerr=[fe], fmt='D', ms=8.5, color=AMBER, mfc=AMBER,
                 mec='white', mew=1.0, ecolor=AMBER, capsize=3, elinewidth=1.3, zorder=6,
                 label='final: d128 L4 + soft-MLM')
    ax2.annotate('final · 1.303 ± 0.004\n(−0.16 vs same-size scratch)', xy=(fx, fy - 0.006),
                 xytext=(0.33, 1.335), fontsize=8.4, color='#7c2d12', ha='left', va='bottom',
                 arrowprops=dict(arrowstyle='-|>', color=AMBER, lw=1.0,
                                 connectionstyle='arc3,rad=0.18'))
    ax2.legend(loc='lower right', fontsize=7.8, handlelength=1.5, borderaxespad=0.5,
               ncol=2, columnspacing=1.2)
    panel_label(ax2, 'b', x=-0.13, y=1.084)

    save(fig, 'fig_results_progression.png')


# --------------------------------------------------------- results Fig B -----
def fig_results_b():
    preds = np.load(ROOT / 'results' / 'preds_final_s0.npz')
    pred, y, ang = preds['test_pred'].astype(float), preds['test_y'].astype(float), preds['test_angle']
    err = pred - y
    mae = np.abs(err).mean()

    fig, axs = plt.subplots(2, 2, figsize=(12.8, 9.6),
                            gridspec_kw=dict(hspace=0.40, wspace=0.27))
    (ax1, ax2), (ax3, ax4) = axs

    # (a) per-angle MAE
    angles = np.arange(0, 75, 5)
    maes, ns = [], []
    for a in angles:
        m = ang == a
        maes.append(np.abs(err[m]).mean())
        ns.append(int(m.sum()))
    maes = np.array(maes)
    bar_cols = ['#93c5fd'] * len(angles)
    for i, a in enumerate(angles):
        if a == 40:
            bar_cols[i] = BLUE
        elif ns[i] < 150:
            bar_cols[i] = '#e2e8f0'
    ax1.bar(angles, maes, width=3.8, color=bar_cols, edgecolor='white', linewidth=0.6, zorder=3)
    ax1.axhline(mae, color=ORANGE, lw=1.3, ls=(0, (4, 2)), zorder=4)
    ax1.text(-3.3, 1.645, f'dashed: overall MAE {mae:.3f}', color='#9a3412', fontsize=8.5,
             ha='left', va='top')
    for a, m_, n_ in zip(angles, maes, ns):
        ax1.text(a, m_ + 0.012, f'{m_:.2f}', ha='center', va='bottom', fontsize=7.4, color='#334155')
        ax1.text(a, 1.005, f'{n_}', ha='center', va='bottom', fontsize=6.3, rotation=90,
                 color='white' if a == 40 else '#475569')
    ax1.set_xticks(angles)
    ax1.set_xticklabels([f'{a}°' for a in angles], fontsize=8.2)
    ax1.set_xlim(-4, 74)
    ax1.set_ylim(0.95, 1.66)
    ax1.set_ylabel('Test MAE (id)')
    ax1.set_xlabel('Wall angle (overhang); sample count per angle printed inside bars')
    ax1.set_title('Accuracy across angles', loc='left', pad=14)
    ax1.grid(axis='x', visible=False)
    panel_label(ax1, 'a', x=-0.10)

    # (b) parity hexbin
    cmap = mcolors.LinearSegmentedColormap.from_list(
        'density', ['#eff6ff', '#bfdbfe', '#60a5fa', '#2563eb', '#1e3a8a'])
    hb = ax2.hexbin(y, pred, gridsize=46, cmap=cmap, mincnt=1, bins='log', linewidths=0.0,
                    extent=(9.5, 30.5, 9.5, 30.5))
    ax2.plot([9.5, 30.5], [9.5, 30.5], color='#334155', lw=1.1, ls=(0, (4, 2)), zorder=4)
    ax2.set_xlim(9.5, 30.5); ax2.set_ylim(9.5, 30.5)
    ax2.set_aspect('equal')
    ax2.set_xlabel('True difficulty (id)')
    ax2.set_ylabel('Predicted difficulty (id)')
    ax2.set_title('Predicted vs. true (n = 8,608)', loc='left', pad=14)
    cb = fig.colorbar(hb, ax=ax2, fraction=0.045, pad=0.02)
    cb.set_label('test samples (log scale)', fontsize=8.4)
    cb.ax.tick_params(labelsize=7.5, length=0)
    cb.outline.set_visible(False)
    ax2.text(0.035, 0.965, f'MAE {mae:.3f}\n±1 V-grade 83.4%\nexact V-grade 39.3%',
             transform=ax2.transAxes, va='top', ha='left', fontsize=8.6, color=INK,
             bbox=dict(boxstyle='round,pad=0.42', fc='white', ec='#e2e8f0', alpha=0.92))
    panel_label(ax2, 'b', x=-0.14)

    # (c) residual histogram
    r = err
    bins = np.arange(-6.5, 6.55, 0.25)
    ax3.hist(r, bins=bins, density=True, color='#93c5fd', edgecolor='white', linewidth=0.4, zorder=3)
    ax3.axvspan(-1, 1, color=ORANGE, alpha=0.08, zorder=1, lw=0)
    ax3.axvline(0, color='#334155', lw=0.9, zorder=4)
    xs = np.linspace(-6.5, 6.5, 400)
    b_lap = 1.18
    ax3.plot(xs, np.exp(-np.abs(xs) / b_lap) / (2 * b_lap), color=ORANGE, lw=1.3, zorder=5,
             label='Laplace(b = 1.18), mean predicted scale')
    ax3.set_xlim(-6.5, 6.5)
    ax3.set_xlabel('Residual: predicted − true (id)')
    ax3.set_ylabel('Density')
    ax3.set_title('Residual distribution', loc='left', pad=14)
    within1_id = 100 * np.mean(np.abs(np.rint(pred) - np.rint(np.clip(y, 10, 33))) <= 1)
    ax3.text(0.975, 0.95,
             f'mean |error| = {mae:.2f}\nmedian |error| = {np.median(np.abs(r)):.2f}\n'
             f'|residual| ≤ 1 id: {100*np.mean(np.abs(r) <= 1):.1f}%\n'
             f'rounded grade within ±1 id: {within1_id:.1f}%',
             transform=ax3.transAxes, ha='right', va='top', fontsize=8.3,
             bbox=dict(boxstyle='round,pad=0.42', fc='white', ec='#e2e8f0', alpha=0.92))
    ax3.legend(loc='upper left', fontsize=7.8, handlelength=1.4, borderaxespad=0.3)
    panel_label(ax3, 'c', x=-0.10)

    # (d) calibration
    b_edges = np.arange(11.5, 30.5, 0.75)
    xc, yc, se, cnt = [], [], [], []
    for lo, hi in zip(b_edges[:-1], b_edges[1:]):
        m = (pred >= lo) & (pred < hi)
        if m.sum() >= 40:
            xc.append(pred[m].mean()); yc.append(y[m].mean())
            se.append(y[m].std(ddof=1) / np.sqrt(m.sum())); cnt.append(int(m.sum()))
    xc = np.array(xc); yc = np.array(yc); se = np.array(se); cnt = np.array(cnt)
    ax4.plot([10, 30], [10, 30], color='#334155', lw=1.1, ls=(0, (4, 2)), zorder=2)
    ax4.errorbar(xc, yc, yerr=1.96 * se, fmt='o', ms=5.5, color=BLUE, mfc=BLUE, mec='white',
                 mew=0.8, ecolor='#93c5fd', elinewidth=1.2, capsize=2.5, zorder=4,
                 label='binned mean ± 95% CI')
    coef = np.polyfit(pred, y, 1)
    fit_x = np.linspace(10.5, 29.5, 50)
    fit_label = f"linear fit: y = {coef[0]:.2f}x {'+' if coef[1] >= 0 else '−'} {abs(coef[1]):.2f}"
    ax4.plot(fit_x, coef[0] * fit_x + coef[1], color=ORANGE, lw=1.5, zorder=3,
             label=fit_label)
    ax4.set_xlim(10.5, 30)
    ax4.set_ylim(10.5, 30)
    ax4.set_aspect('equal')
    ax4.set_xlabel('Predicted difficulty (id)')
    ax4.set_ylabel('Observed mean difficulty (id)')
    ax4.set_title('Calibration', loc='left', pad=14)
    ax4.legend(loc='upper left', fontsize=8.1, handlelength=1.6, borderaxespad=0.4)
    ax4.text(0.975, 0.05, 'dashed: perfect calibration', transform=ax4.transAxes,
             ha='right', va='bottom', fontsize=8.0, color='#64748b')
    panel_label(ax4, 'd', x=-0.14)

    fig.suptitle('Final model on the held-out test set (8,608 climb × angle samples, fingerprint-grouped split)',
                 x=0.5, y=0.965, fontsize=12.5, fontweight='bold', color=INK)
    save(fig, 'fig_results_test.png')


# ------------------------------------------------------------ demo figure ----
def load_final_model():
    import torch
    sys.path.insert(0, str(ROOT / 'src'))
    from models import SetEncoder
    model = SetEncoder(dim=128, layers=4, heads=4, swiglu=True, attnres=True,
                       emb_norm=True, use_mask_flag=True)
    sd = torch.load(ROOT / 'ckpt' / 'final_s0.pt', map_location='cpu')
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def predict_probs(model, tok, tfeat, cfeat, ci, angle):
    """Forward one (climb, angle) the same way KilterDataset + train.py do."""
    import torch
    a, b = tok['offsets'][ci], tok['offsets'][ci + 1]
    tf = tfeat[a:b].copy()
    tf[:, :5] /= 4.0
    ids = np.stack([tok['placement'][a:b], tok['role'][a:b], tok['set_id'][a:b]], axis=1).astype(np.int64)
    cf = cfeat[ci].copy()
    cf[0] /= 30.0; cf[1] /= 20.0; cf[2] /= 20.0; cf[3:] /= 4.0
    L = b - a
    with torch.no_grad():
        pred, _, logits = model(
            torch.from_numpy(tf.astype(np.float32))[None],
            torch.from_numpy(ids)[None],
            torch.from_numpy(cf.astype(np.float32))[None],
            torch.tensor([angle // 5], dtype=torch.long),
            torch.tensor([angle / 90.0], dtype=torch.float32),
            torch.zeros(1, L, dtype=torch.bool))
    p = torch.softmax(logits[0], dim=-1).numpy()
    return float(pred), p


def draw_board_2d(ax, pl, tk, roles_colors=ROLE_COLORS, light=True):
    ax.set_aspect('equal')
    ax.set_axis_off()
    x0, x1 = pl.x.min() - 4, pl.x.max() + 4
    y0, y1 = pl.y.min() - 4, pl.y.max() + 4
    board = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                           boxstyle='round,pad=0,rounding_size=8',
                           fc='#f4f7fb' if light else '#0b111b',
                           ec='#cbd5e1' if light else '#334155', lw=1.2, zorder=0)
    ax.add_patch(board)
    # kickboard band
    ax.add_patch(Rectangle((x0, y0), x1 - x0, 12, fc='#e8eef6' if light else '#0f1723',
                           ec='none', zorder=1))
    ax.plot([x0, x1], [y0 + 12, y0 + 12], color='#d5deea' if light else '#1e293b', lw=0.8,
            zorder=2)
    # unlit holes
    ax.scatter(pl.x, pl.y, s=2.6, c='#c5cfdd' if light else '#243044', linewidths=0,
               zorder=2, alpha=0.9)
    radii = {0: 1.34, 1: 1.0, 2: 1.38, 3: 0.72}
    for xi, yi, role in zip(tk['x_in'], tk['y_in'], tk['role']):
        col = roles_colors[role]
        r = radii[role]
        for mult, alpha in ((4.4, 0.040), (3.5, 0.050), (2.7, 0.062), (2.0, 0.080),
                            (1.5, 0.105), (1.15, 0.14)):
            ax.scatter([xi], [yi], s=62 * (r * mult) ** 2, c=col, alpha=alpha, linewidths=0,
                       zorder=4)
        ax.scatter([xi], [yi], s=62 * r ** 2, c=col, edgecolors='#0f172a' if light else 'none',
                   linewidths=0.55, zorder=5)
    ax.set_xlim(x0 - 7, x1 + 7)
    ax.set_ylim(y0 - 7, y1 + 7)


def fig_demo():
    preds = np.load(ROOT / 'results' / 'preds_final_s0.npz')
    pl, tok, climbs, samples = load_processed()
    tfeat = np.load(PROC / 'token_feats.npy')
    cfeat = np.load(PROC / 'climb_feats.npy')
    model = load_final_model()

    examples = [184241, 77999, 158948]
    featured = 77999

    fig = plt.figure(figsize=(14.4, 8.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.16, 1.0], hspace=0.38, wspace=0.22,
                          left=0.03, right=0.975, top=0.915, bottom=0.075)

    # ---- top row: three 2D boards ----
    for j, ci in enumerate(examples):
        ax = fig.add_subplot(gs[0, j])
        row = samples[(samples.climb_idx == ci) & (samples.angle == 40)].iloc[0]
        p, yv = test_row(preds, ci, 40)
        tk = get_tokens(tok, ci)
        name = climbs.loc[climbs.climb_idx == ci, 'name'].iloc[0]
        draw_board_2d(ax, pl, tk, light=True)
        ax.text(0.03, 1.085, f'({"abc"[j]})  {name}', transform=ax.transAxes, fontsize=10.8,
                fontweight='bold', color=INK, ha='left', va='bottom')
        ax.text(0.03, 1.025, f'{row.v_grade}  ·  40° overhang  ·  {len(tk["role"])} holds',
                transform=ax.transAxes, fontsize=8.5, color='#64748b', ha='left', va='bottom')
        ax.text(0.5, -0.035,
                f'predicted {p:.1f}   vs   true {yv:.1f}   ·   error {p - yv:+.2f} id'.replace('-', '−'),
                transform=ax.transAxes, fontsize=9.4, color='#334155', ha='center', va='top')

    # ---- bottom-left: angle curve for featured climb ----
    axc = fig.add_subplot(gs[1, 0:2])
    fs = samples[samples.climb_idx == featured].sort_values('angle')
    tk = get_tokens(tok, featured)
    grid_ang = np.arange(0, 75, 5)
    pcurve = np.array([predict_probs(model, tok, tfeat, cfeat, featured, int(a))[0]
                       for a in grid_ang])
    axc.fill_between(grid_ang, pcurve - 1.25, pcurve + 1.25, color='#fdba74', alpha=0.20,
                     lw=0, zorder=1)
    axc.plot(grid_ang, pcurve, color=ORANGE, lw=2.0, zorder=4,
             label='model prediction (queried at 15 angles)')
    axc.scatter(grid_ang, pcurve, s=16, color=ORANGE, edgecolors='white', linewidths=0.6, zorder=5)
    sz = 22 + 16 * np.log1p(fs.ascensionist_count.to_numpy())
    axc.scatter(fs.angle, fs.difficulty_average, s=sz, color='#1e293b', edgecolors='white',
                linewidths=0.8, zorder=6, label='community labels (size ∝ log ascents)')
    axc.axvline(40, color='#64748b', lw=1.0, ls=(0, (3, 2)), zorder=2)
    axc.text(41.2, 13.35, '40° featured angle', fontsize=8.2, color='#64748b', ha='left', va='bottom')
    axc.set_xlim(-2, 72)
    axc.set_ylim(13, 27.5)
    axc.set_xticks(np.arange(0, 71, 10))
    axc.set_yticks(np.arange(14, 27, 2))
    axc.set_xlabel('Wall angle (degrees overhang)')
    axc.set_ylabel('Difficulty (Kilter id)\n(right axis: V grade)')
    axc.set_title('“Children Under the Stairs” at every angle', loc='left', pad=12)
    # right axis: V grades at their median id
    axr = axc.secondary_yaxis('right')
    vpos = {16: 'V3', 18: 'V4', 20: 'V5', 22: 'V6', 23: 'V7', 24: 'V8'}
    axr.set_yticks([16, 18.5, 20.5, 22, 23, 24.5])
    axr.set_yticklabels(['V3', 'V4', 'V5', 'V6', 'V7', 'V8'], fontsize=8.2, color='#64748b')
    axr.tick_params(length=0)
    axr.set_ylabel('')
    axr.spines['right'].set_visible(False)
    axr.spines['top'].set_visible(False); axr.spines['left'].set_visible(False)
    axr.spines['bottom'].set_visible(False)
    leg = axc.legend(loc='upper left', fontsize=8.5, handlelength=1.8, borderaxespad=0.5,
                     ncol=1)
    # order legend: prediction, labels
    handles, labels = axc.get_legend_handles_labels()
    axc.legend([handles[1], handles[0]], [labels[1], labels[0]], loc='upper left', fontsize=8.5,
               handlelength=1.6, borderaxespad=0.5)
    axc.grid(axis='x', alpha=0.7)
    panel_label(axc, 'd', x=-0.055, y=1.10)

    # ---- bottom-right: grade-bin distribution at 40° ----
    axd = fig.add_subplot(gs[1, 2])
    p40, probs = predict_probs(model, tok, tfeat, cfeat, featured, 40)
    row = samples[(samples.climb_idx == featured) & (samples.angle == 40)].iloc[0]
    bins = np.arange(10, 34)
    e = float((probs * bins).sum())
    colors_bar = ['#bfdbfe'] * len(bins)
    for k, b in enumerate(bins):
        if b == int(np.rint(p40)):
            colors_bar[k] = '#60a5fa'
    axd.bar(bins, probs, width=0.8, color=colors_bar, edgecolor='white', linewidth=0.5, zorder=3)
    axd.axvline(p40, color=ORANGE, lw=1.5, ls=(0, (4, 2)), zorder=4, label=f'predicted {p40:.1f}')
    axd.axvline(row.difficulty_average, color=INK, lw=1.3, ls=(0, (2, 2)), zorder=4,
                label=f'true {row.difficulty_average:.1f}')
    p_lo, p_hi = 19, 21
    mass = probs[(bins >= p_lo) & (bins <= p_hi)].sum()
    axd.text(0.03, 0.96, f'P(grade 19–21) = {100 * mass:.0f}%\nE[grade] = {e:.1f}',
             transform=axd.transAxes, ha='left', va='top', fontsize=8.5, color='#334155',
             bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='#e2e8f0', alpha=0.92))
    axd.set_xlim(9.3, 33.7)
    axd.set_ylim(0, 0.335)
    axd.set_xticks([10, 14, 18, 22, 26, 30, 33])
    axd.set_xlabel('Kilter difficulty id')
    axd.set_ylabel('Softmax probability')
    axd.set_title('Grade-bin head at 40°', loc='left', pad=12)
    axd.legend(loc='upper right', fontsize=8.2, handlelength=1.5, borderaxespad=0.4)
    panel_label(axd, 'e', x=-0.13, y=1.10)

    save(fig, 'fig_demo_climbs.png')


# ---------------------------------------------------------- method figure ----
def fig_method():
    fig = plt.figure(figsize=(15.0, 6.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 150); ax.set_ylim(0, 69)
    ax.set_aspect('equal'); ax.set_axis_off()

    def box(x, y, w, h, fc='white', ec='#cbd5e1', lw=1.2, r=1.4, z=2):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                           fc=fc, ec=ec, lw=lw, zorder=z)
        ax.add_patch(p)
        return p

    def arrow(x1, y1, x2, y2, color='#475569', lw=1.6, rad=0.0, z=3, style='-|>', ms=12):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms,
                            lw=lw, color=color, zorder=z,
                            connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0)
        ax.add_patch(a)
        return a

    def txt(x, y, s, size=9.0, color=INK, weight='normal', ha='left', va='center', **kw):
        ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=5, **kw)

    # ============ top row: data → tokens → model → heads ============
    # A. climb frames
    box(2, 41.5, 27, 15.5, fc='#f8fafc', ec='#cbd5e1')
    txt(4.2, 54.0, 'Climb frames', size=10.5, weight='bold')
    txt(4.2, 50.0, 'p1192r42 p1200r43 …', size=8.3, color='#1e293b', family='monospace')
    txt(4.2, 46.6, 'p1212r13 p1234r14 …', size=8.3, color='#1e293b', family='monospace')
    txt(4.2, 43.2, 'hold placement id + role id', size=8.0, color='#64748b')
    arrow(29.2, 49.2, 33.0, 49.2)

    # B. tokenise holds
    box(33, 38.0, 47.5, 21.5, fc='#eff6ff', ec='#93c5fd')
    txt(35.0, 56.9, 'Tokenise holds  →  unordered set', size=10.5, weight='bold')

    def pill(x, y, w, h, s, fc='white', ec='#bfdbfe', size=8.0, color='#1e3a8a'):
        box(x, y, w, h, fc=fc, ec=ec, lw=0.9, r=0.9, z=3)
        txt(x + w / 2, y + h / 2 + 0.1, s, size=size, color=color, ha='center', va='center')

    pill(35.0, 49.4, 20.0, 4.2, 'x, y  (metres)')
    pill(56.3, 49.4, 22.0, 4.2, 'd to nearest hold / hand / foot')
    pill(35.0, 44.2, 14.5, 4.2, 'y-rank in climb')
    pill(52.8, 44.2, 25.5, 4.2, 'role · set · placement-id emb')
    pill(35.0, 39.3, 43.3, 4.2, '+ global token: angle emb + scalar, bbox, [CLS]',
         fc='#dbeafe', ec='#93c5fd', color='#1e40af')
    arrow(81.0, 49.2, 85.0, 49.2)

    # C. set encoder (dark)
    box(85, 38.0, 29.0, 21.5, fc='#0f172a', ec='#0f172a')
    txt(87.2, 56.9, 'SetEncoder  × 4 blocks', size=10.5, weight='bold', color='white')
    txt(87.2, 53.4, 'd = 128 · 4 heads · pre-norm', size=8.2, color='#94a3b8')
    for k, s in enumerate(['self-attention + AttnRes', 'SwiGLU feed-forward', 'emb-norm']):
        yy = 49.5 - k * 3.8
        ax.plot([87.3], [yy], marker='o', ms=2.4, color='#38bdf8', zorder=6)
        txt(89.0, yy, s, size=8.3, color='#e2e8f0')
    txt(87.2, 39.6, 'pool:  [CLS] ‖ mean(holds)', size=8.2, color='#7dd3fc')

    # heads
    arrow(114.2, 52.0, 118.5, 52.0)
    arrow(114.2, 45.0, 118.5, 37.5)
    box(118.5, 45.5, 29.5, 14.5, fc='white', ec='#93c5fd')
    txt(120.3, 56.8, 'Regression head', size=10.0, weight='bold')
    txt(120.3, 52.6, 'SmoothL1 loss on difficulty_average', size=8.2, color='#334155')
    txt(120.3, 48.8, '→  continuous difficulty id  (1.30 MAE)', size=8.2, color='#1e40af')
    box(118.5, 27.5, 29.5, 14.5, fc='white', ec='#93c5fd')
    txt(120.3, 38.8, 'Grade-bin head', size=10.0, weight='bold')
    txt(120.3, 34.6, '24-way cross-entropy · grade ids 10–33', size=8.2, color='#334155')
    txt(120.3, 30.8, 'auxiliary weight  0.3', size=8.2, color='#1e40af')

    # ============ bottom row: masked-hold pretraining ============
    box(2, 2.5, 84.5, 26.5, fc='#fff7ed', ec='#fdba74', lw=1.3)
    txt(4.2, 26.4, 'Masked-hold pretraining  ·  267k unlabeled climbs (train + val only)',
        size=10.5, weight='bold', color='#9a3412')

    # hold tokens illustration
    n_tok = 7
    xs_tok = np.linspace(7.5, 30.0, n_tok)
    y_tok = 17.2
    masked_k = 3
    for k, xk in enumerate(xs_tok):
        if k == masked_k:
            ax.scatter([xk], [y_tok], s=330, facecolors='white', edgecolors='#9a3412',
                       linewidths=1.4, linestyle='--', zorder=6)
            txt(xk, y_tok - 0.05, '?', size=12.5, weight='bold', color='#9a3412', ha='center')
        else:
            c = [ROLE_COLORS[0], ROLE_COLORS[1], ROLE_COLORS[2], ROLE_COLORS[3]][k % 4]
            ax.scatter([xk], [y_tok], s=300, facecolors=c, edgecolors='#ffffff',
                       linewidths=1.0, zorder=6)
    ax.scatter([xs_tok[masked_k]], [y_tok], s=520, facecolors='none', edgecolors='#f97316',
               linewidths=1.4, zorder=5)
    txt(18.8, 11.9, 'mask 15% of hold tokens', size=8.4, color='#7c2d12', ha='center')
    txt(18.8, 8.2, '(all inputs of that token zeroed)', size=7.8, color='#9a3412', ha='center')

    arrow(32.0, 17.2, 37.5, 17.2, color='#c2410c')

    # prediction targets box
    box(38.0, 6.0, 46.5, 17.4, fc='white', ec='#fdba74', lw=1.1)
    txt(40.0, 20.9, 'Predict each masked hold', size=9.5, weight='bold', color='#9a3412')
    bullets = [
        'soft spatial distribution over 692 placements',
        'Gaussian kernel · σ = 6 cm  (+ expected distance)',
        'role · set · (x, y)  — summed over masked positions',
    ]
    for k, s in enumerate(bullets):
        yy = 17.0 - k * 3.6
        ax.plot([40.3], [yy], marker='o', ms=2.2, color='#f97316', zorder=6)
        txt(41.6, yy, s, size=8.1, color='#334155')

    # arrow: pretrain weights -> encoder (elbow routed through the gap)
    elbow = FancyArrowPatch((86.5, 19.5), (92.5, 37.9), arrowstyle='-|>', mutation_scale=13,
                            lw=1.7, color='#c2410c', zorder=3, shrinkA=0, shrinkB=0,
                            connectionstyle='angle,angleA=0,angleB=90,rad=0')
    ax.add_patch(elbow)
    txt(93.7, 27.8, 'initialise weights  ·  fine-tune 15 epochs', size=7.8, color='#9a3412',
        ha='center', va='center', rotation=90)

    # notes block
    txt(96.0, 27.1, 'Two-stage recipe', size=9.8, weight='bold', color=INK)
    notes = [
        ('1', 'Pretrain · 12 epochs, 267k unlabeled climbs',
         'mask 15% of holds → soft placement / role / set / xy'),
        ('2', 'Fine-tune · 15 epochs, 69,227 labeled samples',
         'SmoothL1 + 0.3·CE(24 bins), weight √log(1 + ascents)'),
        ('3', '3 seeds → test MAE 1.303 ± 0.004, ±1 V 83.4%',
         '1.13 M parameters · ~100 s per fine-tune on one GPU'),
    ]
    yy = 22.0
    for i, (mark, head, sub) in enumerate(notes):
        ax.scatter([97.6], [yy + 0.1], s=150, facecolors='#eff6ff', edgecolors='#93c5fd',
                   linewidths=0.9, zorder=5)
        txt(97.6, yy, mark, size=7.8, weight='bold', color='#1e40af', ha='center')
        txt(100.4, yy + 0.3, head, size=8.6, weight='bold', color='#1e293b')
        txt(100.4, yy - 2.5, sub, size=8.0, color='#64748b')
        yy -= 7.0

    save(fig, 'fig_method.png')


if __name__ == '__main__':
    setup_style()
    all_targets = ['hero', 'results_a', 'results_b', 'demo', 'method']
    targets = sys.argv[1:] or all_targets
    if 'hero' in targets:
        fig_hero()
    if 'results_a' in targets:
        fig_results_a()
    if 'results_b' in targets:
        fig_results_b()
    if 'demo' in targets:
        fig_demo()
    if 'method' in targets:
        fig_method()
