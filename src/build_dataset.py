"""Build the processed Kilter dataset (layout 1) from the Boardsesh snapshot + legacy Aurora DB.

Sources
- data/kilter1.db   : Boardsesh snapshot 2026-10-03 (climbs + climb_stats, layout 1)
- data/kilter_old.db: last Aurora-era Kilter DB (placements -> holes x/y, placement_roles, difficulty_grades)

Outputs (data/processed/)
- climbs.parquet        one row per climb (uuid, counts, fingerprint, split, ...)
- tokens.npz            CSR-style token arrays (offsets, placement, role, set, x_in, y_in)
- samples.parquet       one row per (climb, angle) with grade labels
- placements.csv        placement -> hole -> x/y/set
- difficulty_grades.csv difficulty id <-> Font <-> V
"""
import hashlib
import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

import os
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SNAP = Path(os.environ.get('KILTER_SNAPSHOT', DATA / 'kilter1.db'))
OUT = Path(os.environ.get('KILTER_OUT', DATA / 'processed'))
OUT.mkdir(parents=True, exist_ok=True)

FRAME_RE = re.compile(r'p(\d+)r(\d+)')
ROLE_FAMILY = {
    12: 0, 20: 0, 24: 0, 28: 0, 32: 0, 42: 0,  # start
    13: 1, 21: 1, 25: 1, 29: 1, 33: 1, 43: 1,  # hand / middle
    14: 2, 22: 2, 26: 2, 30: 2, 34: 2, 44: 2,  # finish
    15: 3, 23: 3, 27: 3, 31: 3, 35: 3, 45: 3,  # foot
}
ROLE_NAMES = ['start', 'hand', 'finish', 'foot']
INCH_TO_M = 0.0254


def load_geometry():
    con = sqlite3.connect(DATA / 'kilter_old.db')
    cur = con.cursor()
    holes = {r[0]: (r[1], r[2]) for r in cur.execute('select id, x, y from holes')}
    placements = {}
    for pid, hole_id, set_id, default_role in cur.execute(
            'select id, hole_id, set_id, default_placement_role_id from placements where layout_id=1'):
        placements[pid] = dict(hole_id=hole_id, set_id=set_id, default_role=default_role,
                               x=holes[hole_id][0], y=holes[hole_id][1])
    grades = pd.read_sql_query('select difficulty, boulder_name, route_name, is_listed from difficulty_grades', con)
    grades['v_grade'] = grades['boulder_name'].str.split('/').str[-1]
    con.close()
    return placements, grades


def parse_frames(frames, placements):
    toks = []
    for m in FRAME_RE.finditer(frames or ''):
        pid = int(m.group(1)); role = int(m.group(2))
        p = placements.get(pid)
        if p is None or role not in ROLE_FAMILY:
            return None
        toks.append((pid, ROLE_FAMILY[role], p['set_id'], p['x'], p['y']))
    if not toks:
        return None
    return toks


def main():
    placements, grades = load_geometry()
    print(f'placements(layout1)={len(placements)}  grades={len(grades)}')

    new = sqlite3.connect(SNAP)
    climbs = pd.read_sql_query(
        """select uuid, layout_id, setter_username, name, description, hsm,
                  edge_left, edge_right, edge_bottom, edge_top, frames,
                  is_draft, is_listed, is_hidden, missing_hold_count,
                  compatible_size_ids, hold_fingerprint, created_at, published_at
           from board_climbs where layout_id=1""", new)
    stats = pd.read_sql_query(
        """select climb_uuid, angle, display_difficulty, benchmark_difficulty,
                  ascensionist_count, difficulty_average, quality_average,
                  fa_username, fa_at
           from board_climb_stats""", new)
    new.close()
    print(f'raw layout1 climbs={len(climbs)}  stats rows={len(stats)}')

    # ---- clean climbs ----
    before = len(climbs)
    log = {}
    climbs = climbs[climbs.is_listed == 1]
    log['is_listed'] = before - len(climbs)
    before = len(climbs)
    climbs = climbs[(climbs.is_draft == 0) & (climbs.is_hidden == 0)]
    log['draft/hidden'] = before - len(climbs)
    before = len(climbs)
    climbs['frames'] = climbs['frames'].fillna('')
    parsed = [parse_frames(f, placements) for f in climbs['frames']]
    climbs['tokens'] = parsed
    climbs = climbs[climbs.tokens.notna()]
    log['parse_failed_or_empty'] = before - len(climbs)
    before = len(climbs)
    climbs['n_holds'] = climbs.tokens.map(len)
    climbs = climbs[(climbs.n_holds >= 2) & (climbs.n_holds <= 60)]
    log['n_holds_out_of_range'] = before - len(climbs)

    # role sanity: need >=1 start and >=1 finish
    before = len(climbs)
    def role_counts(t):
        c = np.bincount([x[1] for x in t], minlength=4)
        return c
    rc = np.stack([role_counts(t) for t in climbs.tokens])
    climbs['n_start'] = rc[:, 0]; climbs['n_hand'] = rc[:, 1]
    climbs['n_finish'] = rc[:, 2]; climbs['n_foot'] = rc[:, 3]
    climbs = climbs[(climbs.n_start >= 1) & (climbs.n_finish >= 1)]
    log['no_start_or_finish'] = before - len(climbs)
    climbs = climbs.reset_index(drop=True)

    # fingerprint (uuid-independent dedupe key) and near-dupe groups
    def fp(tokens):
        key = '|'.join(f'{p}:{r}' for p, r, *_ in sorted(tokens))
        return hashlib.sha1(key.encode()).hexdigest()[:16]
    climbs['fp'] = [fp(t) for t in climbs.tokens]
    dup_mask = climbs.duplicated('fp', keep=False)
    log['dup_climbs_fp'] = int(dup_mask.sum())
    log['dup_groups'] = int(climbs.loc[dup_mask, 'fp'].nunique())

    # deterministic fingerprint-grouped split 80/10/10 (same hold layout never straddles splits)
    rng = np.random.default_rng(42)
    groups = climbs.fp.unique()
    perm = rng.permutation(len(groups))
    n_val = int(0.1 * len(groups)); n_test = int(0.1 * len(groups))
    gsplit = {}
    for k, gi in enumerate(perm):
        gsplit[groups[gi]] = 'val' if k < n_val else ('test' if k < n_val + n_test else 'train')
    climbs['split'] = climbs.fp.map(gsplit)

    # ---- token arrays (CSR) ----
    placement_ids = sorted(placements)
    pid2idx = {p: i for i, p in enumerate(placement_ids)}
    set_ids = sorted({p['set_id'] for p in placements.values()})
    set2idx = {s: i for i, s in enumerate(set_ids)}
    offsets = np.zeros(len(climbs) + 1, dtype=np.int64)
    tok_placement, tok_role, tok_set, tok_x, tok_y = [], [], [], [], []
    for i, toks in enumerate(climbs.tokens):
        offsets[i + 1] = offsets[i] + len(toks)
        for pid, role, set_id, x, y in toks:
            tok_placement.append(pid2idx[pid]); tok_role.append(role)
            tok_set.append(set2idx[set_id]); tok_x.append(x); tok_y.append(y)
    tokens_npz = dict(
        offsets=offsets,
        placement=np.asarray(tok_placement, dtype=np.int16),
        role=np.asarray(tok_role, dtype=np.int8),
        set_id=np.asarray(tok_set, dtype=np.int8),
        x_in=np.asarray(tok_x, dtype=np.float32),
        y_in=np.asarray(tok_y, dtype=np.float32),
    )
    print('token arrays:', {k: (v.shape, v.dtype) for k, v in tokens_npz.items()})

    # ---- samples: climb x angle with stats ----
    climbs['climb_idx'] = np.arange(len(climbs))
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
    # junk rows: difficulty_average == 1.0 (placeholder, 111 rows with asc>=5)
    stats['label_valid'] = stats.grade_id.between(10, 33).astype(int)
    stats['usable'] = ((stats.ascensionist_count.fillna(0) >= 5) & (stats.label_valid == 1)).astype(int)

    # ---- save ----
    climbs_out = climbs.drop(columns=['tokens', 'frames', 'description']).copy()
    climbs_out.to_parquet(OUT / 'climbs.parquet', index=False)
    np.savez_compressed(OUT / 'tokens.npz', **tokens_npz)
    stats.to_parquet(OUT / 'samples.parquet', index=False)
    grades.to_csv(OUT / 'difficulty_grades.csv', index=False)
    pd.DataFrame([dict(placement_id=pid, **placements[pid]) for pid in placement_ids]).to_csv(
        OUT / 'placements.csv', index=False)
    (OUT / 'build_log.json').write_text(json.dumps({
        'snapshot': 'kilter1.db 2026-10-03 layout1',
        'climbs_kept': int(len(climbs)),
        'samples_total': int(len(stats)),
        'samples_usable_asc5': int(stats.usable.sum()),
        'filters_dropped': log,
        'sets': set_ids,
    }, indent=2))

    # ---- summary ----
    print('climbs kept:', len(climbs), ' dropped:', log)
    print('holds/climb: mean %.2f median %.0f p95 %.0f max %d' % (
        climbs.n_holds.mean(), climbs.n_holds.median(), climbs.n_holds.quantile(.95), climbs.n_holds.max()))
    print('role totals:', climbs[['n_start', 'n_hand', 'n_finish', 'n_foot']].sum().to_dict())
    print('samples:', len(stats), 'usable(asc>=5):', int(stats.usable.sum()),
          'climbs with usable:', stats.loc[stats.usable == 1, 'climb_idx'].nunique())
    print('angles top:', stats.groupby('angle').size().sort_values(ascending=False).head(6).to_dict())
    print('grade dist (usable):', stats[stats.usable == 1].grade_id.value_counts().sort_index().to_dict())
    print('v_grade dist (usable):', stats[stats.usable == 1].v_grade.value_counts().to_dict())
    us = stats[stats.usable == 1]
    print('usable split counts:', us.split.value_counts().to_dict())


if __name__ == '__main__':
    main()
