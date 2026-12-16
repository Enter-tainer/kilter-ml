"""Build a cross-board (Tension layout 9) processed dataset in the same format as data/processed/ (Kilter).

Usage: python build_cross.py --board tension
Inputs:  data/cross/tension9.db (Boardsesh tension/9 snapshot 2026-10-03), data/cross/tension_old.db (Aurora Tension DB)
Outputs: data/cross/tension/processed/{climbs.parquet, tokens.npz, samples.parquet,
         token_feats.npy, climb_feats.npy, placements.csv, difficulty_grades.csv, build_log.json}
"""
import argparse
import hashlib
import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FRAME_RE = re.compile(r'p(\d+)r(\d+)')
INCH = 0.0254

CFG = {
    'tension': dict(snapshot=ROOT / 'data/cross/tension9.db', old=ROOT / 'data/cross/tension_old.db',
                    layout_id=9, out=ROOT / 'data/cross/tension/processed'),
}


def family_from_name(name):
    n = (name or '').lower()
    if n.startswith('start'):
        return 0
    if n.startswith('middle') or n == 'hand':
        return 1
    if n.startswith('finish'):
        return 2
    if n.startswith('foot'):
        return 3
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--board', default='tension')
    args = ap.parse_args()
    cfg = CFG[args.board]
    OUT = cfg['out']; OUT.mkdir(parents=True, exist_ok=True)

    old = sqlite3.connect(cfg['old']); oc = old.cursor()
    # roles from placement_roles by name
    role_map = {}
    for rid, pname in oc.execute('select id, name from placement_roles'):
        fam = family_from_name(pname)
        if fam is not None:
            role_map[rid] = fam
    # sets: foot set -> 1 else 0
    setname = {r[0]: r[1] for r in oc.execute('select id, name from sets')}
    holes = {r[0]: (r[1], r[2]) for r in oc.execute('select id, x, y from holes')}
    placements = {}
    for pid, hole_id, set_id, drole in oc.execute(
            'select id, hole_id, set_id, default_placement_role_id from placements where layout_id=?',
            (cfg['layout_id'],)):
        hx, hy = holes[hole_id]
        s_idx = 1 if 'foot' in setname.get(set_id, '').lower() else 0
        placements[pid] = dict(hole_id=hole_id, set_id=s_idx, role=role_map.get(drole, 1),
                               x=hx, y=hy)
    grades = pd.read_sql_query('select difficulty, boulder_name, route_name, is_listed from difficulty_grades', old)
    grades['v_grade'] = grades['boulder_name'].str.split('/').str[-1]
    old.close()
    print(f'placements={len(placements)} roles={sorted(set(role_map))} grade_ids={len(grades)}')

    new = sqlite3.connect(cfg['snapshot'])
    climbs = pd.read_sql_query(
        """select uuid, layout_id, setter_username, name, description, hsm,
                  edge_left, edge_right, edge_bottom, edge_top, frames,
                  is_draft, is_listed, is_hidden, missing_hold_count,
                  compatible_size_ids, hold_fingerprint, created_at, published_at
           from board_climbs where layout_id=?""", new, params=(cfg['layout_id'],))
    stats = pd.read_sql_query(
        """select climb_uuid, angle, display_difficulty, benchmark_difficulty,
                  ascensionist_count, difficulty_average, quality_average, fa_username, fa_at
           from board_climb_stats""", new)
    new.close()
    print(f'raw climbs={len(climbs)} stats={len(stats)}')

    # clean climbs
    climbs = climbs[climbs.is_listed == 1]
    climbs = climbs[(climbs.is_draft == 0) & (climbs.is_hidden == 0)]
    climbs['frames'] = climbs['frames'].fillna('')

    def parse(frames):
        toks = []
        for m in FRAME_RE.finditer(frames):
            pid_, rid_ = int(m.group(1)), int(m.group(2))
            p = placements.get(pid_)
            if p is None or rid_ not in role_map:
                return None
            toks.append((pid_, role_map[rid_], p['set_id'], p['x'], p['y']))
        return toks or None

    climbs['tokens'] = [parse(f) for f in climbs['frames']]
    climbs = climbs[climbs.tokens.notna()]
    climbs['n_holds'] = climbs.tokens.map(len)
    climbs = climbs[(climbs.n_holds >= 2) & (climbs.n_holds <= 60)]
    rc = np.stack([np.bincount([x[1] for x in t], minlength=4) for t in climbs.tokens])
    climbs['n_start'] = rc[:, 0]; climbs['n_hand'] = rc[:, 1]; climbs['n_finish'] = rc[:, 2]; climbs['n_foot'] = rc[:, 3]
    climbs = climbs[(climbs.n_start >= 1) & (climbs.n_finish >= 1)].reset_index(drop=True)

    def fp(toks):
        key = '|'.join(f'{p}:{r}' for p, r, *_ in sorted(toks))
        return hashlib.sha1(key.encode()).hexdigest()[:16]
    climbs['fp'] = [fp(t) for t in climbs.tokens]

    rng = np.random.default_rng(42)
    groups = climbs.fp.unique(); perm = rng.permutation(len(groups))
    n_val = int(0.1 * len(groups)); n_test = int(0.1 * len(groups))
    gsplit = {}
    for k, gi in enumerate(perm):
        gsplit[groups[gi]] = 'val' if k < n_val else ('test' if k < n_val + n_test else 'train')
    climbs['split'] = climbs.fp.map(gsplit)
    climbs['climb_idx'] = np.arange(len(climbs))

    # tokens CSR
    pids_sorted = sorted(placements)
    pid2idx = {p: i for i, p in enumerate(pids_sorted)}
    offsets = np.zeros(len(climbs) + 1, dtype=np.int64)
    tp, tr_, ts, tx, ty = [], [], [], [], []
    for i, toks in enumerate(climbs.tokens):
        offsets[i + 1] = offsets[i] + len(toks)
        for pid_, role, sid, x, y in toks:
            tp.append(pid2idx[pid_]); tr_.append(role); ts.append(sid); tx.append(x); ty.append(y)
    tok = dict(offsets=offsets, placement=np.asarray(tp, dtype=np.int16),
               role=np.asarray(tr_, dtype=np.int8), set_id=np.asarray(ts, dtype=np.int8),
               x_in=np.asarray(tx, dtype=np.float32), y_in=np.asarray(ty, dtype=np.float32))
    np.savez_compressed(OUT / 'tokens.npz', **tok)

    # token / climb features (same as featurize.py)
    x = tok['x_in'].astype(np.float32) * INCH; y = tok['y_in'].astype(np.float32) * INCH
    role = tok['role']
    ntok = len(x); feats = np.zeros((ntok, 6), dtype=np.float32)
    cfeats = np.zeros((len(climbs), 6), dtype=np.float32)
    for ci in range(len(climbs)):
        a, b = offsets[ci], offsets[ci + 1]
        xa = x[a:b]; ya = y[a:b]; ra = role[a:b]; m = b - a
        d2 = (xa[:, None] - xa[None, :]) ** 2 + (ya[:, None] - ya[None, :]) ** 2
        np.fill_diagonal(d2, np.inf)
        dall = np.sqrt(d2.min(1)); dall = np.where(np.isfinite(dall), dall, 0)
        hand = ra == 1
        if hand.any():
            dh = np.sqrt(d2[:, hand].min(1)); dh = np.where(np.isfinite(dh), dh, 0)
        else:
            dh = np.zeros(m, dtype=np.float32)
        foot = ra == 3
        if foot.any():
            df = np.sqrt(d2[:, foot].min(1)); df = np.where(np.isfinite(df), df, 0)
        else:
            df = np.zeros(m, dtype=np.float32)
        order = np.argsort(np.argsort(ya)); yrank = order / max(m - 1, 1)
        feats[a:b, 0] = xa; feats[a:b, 1] = ya; feats[a:b, 2] = dall; feats[a:b, 3] = dh
        feats[a:b, 4] = df; feats[a:b, 5] = yrank
        cfeats[ci] = [m, int(hand.sum()), int(foot.sum()), xa.max() - xa.min(), ya.max() - ya.min(), ya.mean()]
    np.save(OUT / 'token_feats.npy', feats); np.save(OUT / 'climb_feats.npy', cfeats)

    # samples
    uuid2idx = dict(zip(climbs.uuid, climbs.climb_idx))
    stats['climb_idx'] = stats.climb_uuid.map(uuid2idx)
    stats = stats[stats.climb_idx.notna()].copy()
    stats['climb_idx'] = stats.climb_idx.astype(int)
    stats = stats.merge(climbs[['climb_idx', 'split']], on='climb_idx', how='left')
    stats = stats[stats.difficulty_average.notna()].copy()
    stats['grade_id'] = np.rint(stats.difficulty_average).astype(int).clip(1, 39)
    g = grades.set_index('difficulty')
    stats['boulder_name'] = stats.grade_id.map(g.boulder_name)
    stats['v_grade'] = stats.grade_id.map(g.v_grade)
    stats['label_valid'] = stats.grade_id.between(10, 33).astype(int)
    stats['usable'] = ((stats.ascensionist_count.fillna(0) >= 5) & (stats.label_valid == 1)).astype(int)
    print('cleaned climbs:', len(climbs), 'samples:', len(stats), 'usable:', int(stats.usable.sum()))
    print('splits:', stats[stats.usable == 1].split.value_counts().to_dict(), 'climbs:',
          climbs.split.value_counts().to_dict())
    print('grade dist:', stats[stats.usable == 1].grade_id.value_counts().sort_index().to_dict())
    print('angles top:', stats[stats.usable == 1].angle.value_counts().head(5).to_dict())

    climbs.drop(columns=['tokens', 'frames', 'description']).to_parquet(OUT / 'climbs.parquet', index=False)
    stats.to_parquet(OUT / 'samples.parquet', index=False)
    grades.to_csv(OUT / 'difficulty_grades.csv', index=False)
    pd.DataFrame([dict(placement_id=p, **placements[p]) for p in pids_sorted]).to_csv(OUT / 'placements.csv', index=False)
    (OUT / 'build_log.json').write_text(json.dumps(dict(board=args.board, climbs=int(len(climbs)),
                                                        samples=int(len(stats)),
                                                        usable=int(stats.usable.sum())), indent=2))


if __name__ == '__main__':
    main()
