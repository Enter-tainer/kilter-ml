"""Build a processed dataset for any board_type/layout from a Boardsesh snapshot + hardware catalog.

Usage: python build_board.py --board moonboard --layout 2 --snapshot data/cross/moonboard2.db \
           --hw catalog.db --out data/cross/moonboard/processed --x-scale 8.75 --y-scale 8.0
Roles: mapped by name for boards present in hw.board_placement_roles; --role-map overrides
(e.g. moonboard: 42=start,43=hand,44=finish + optional foot role).
"""
import argparse, hashlib, json, re, sqlite3
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FRAME_RE = re.compile(r'p(\d+)r(\d+)')
INCH = 0.0254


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
    ap.add_argument('--board', required=True)
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--snapshot', required=True)
    ap.add_argument('--hw', required=True, help='sqlite catalog with board_holes/board_placements/board_difficulty_grades')
    ap.add_argument('--out', required=True)
    ap.add_argument('--x-scale', type=float, default=1.0, help='coordinate units -> inches')
    ap.add_argument('--y-scale', type=float, default=1.0)
    ap.add_argument('--role-map', default='', help='e.g. "42:0,43:1,44:2" overrides names')
    ap.add_argument('--pid-offset', type=int, default=0, help='added to frame placement ids before lookup (snapshot ids may be catalog ids minus offset)')
    args = ap.parse_args()
    OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)

    hw = sqlite3.connect(args.hw); hc = hw.cursor()
    # roles
    role_map = {}
    for rid, rname, btype in hc.execute('select id, name, board_type from board_placement_roles'):
        if btype == args.board:
            fam = family_from_name(rname)
            if fam is not None:
                role_map[rid] = fam
    if args.role_map:
        role_map = {int(k): int(v) for k, v in (kv.split(':') for kv in args.role_map.split(','))}
    # sets: name contains foot -> set 1 else 0 (only used for token set feature)
    setname = {r[0]: r[1] for r in hc.execute('select id, name from board_sets where board_type=?', (args.board,))}
    holes = {r[0]: (r[1], r[2]) for r in hc.execute('select id, x, y from board_holes where board_type=?', (args.board,))}
    placements = {}
    for pid, hole_id, set_id in hc.execute(
            'select id, hole_id, set_id from board_placements where board_type=? and layout_id=?',
            (args.board, args.layout)):
        hx, hy = holes[hole_id]
        s_idx = 1 if 'foot' in setname.get(set_id, '').lower() else 0
        placements[pid] = dict(hole_id=hole_id, set_id=s_idx, x=float(hx) * args.x_scale, y=float(hy) * args.y_scale)
    grades = pd.read_sql_query(
        'select difficulty, boulder_name, route_name, is_listed from board_difficulty_grades where board_type=?',
        hw, params=(args.board,))
    grades['v_grade'] = grades['boulder_name'].astype(str).str.split('/').str[-1]
    hw.close()
    print(f'placements={len(placements)} roles={sorted(set(role_map))} grade_ids={len(grades)}')

    new = sqlite3.connect(args.snapshot)
    climbs = pd.read_sql_query('select * from board_climbs where layout_id=?', new, params=(args.layout,))
    stats = pd.read_sql_query('select * from board_climb_stats', new)
    new.close()
    cols = set(climbs.columns)
    for c in ['is_draft', 'is_hidden', 'missing_hold_count', 'setter_username', 'name', 'hsm',
              'edge_left', 'edge_right', 'edge_bottom', 'edge_top', 'compatible_size_ids',
              'hold_fingerprint', 'created_at', 'published_at']:
        if c not in cols:
            climbs[c] = np.nan
    print(f'raw climbs={len(climbs)} stats={len(stats)}')

    climbs = climbs[climbs.is_listed == 1]
    climbs = climbs[(climbs.is_draft.fillna(0) == 0) & (climbs.is_hidden.fillna(0) == 0)]
    climbs['frames'] = climbs['frames'].fillna('')

    def parse(frames):
        toks = []
        for m in FRAME_RE.finditer(frames):
            pid_, rid_ = int(m.group(1)) + args.pid_offset, int(m.group(2))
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

    x = tok['x_in'].astype(np.float32) * INCH; y = tok['y_in'].astype(np.float32) * INCH
    role = tok['role']; ntok = len(x)
    feats = np.zeros((ntok, 6), dtype=np.float32); cfeats = np.zeros((len(climbs), 6), dtype=np.float32)
    for ci in range(len(climbs)):
        a, b = offsets[ci], offsets[ci + 1]
        xa = x[a:b]; ya = y[a:b]; ra = role[a:b]; m = b - a
        d2 = (xa[:, None] - xa[None, :]) ** 2 + (ya[:, None] - ya[None, :]) ** 2
        np.fill_diagonal(d2, np.inf)
        dall = np.sqrt(d2.min(1)); dall = np.where(np.isfinite(dall), dall, 0)
        hand = ra == 1
        dh = np.sqrt(d2[:, hand].min(1)) if hand.any() else np.zeros(m, dtype=np.float32)
        dh = np.where(np.isfinite(dh), dh, 0)
        foot = ra == 3
        df = np.sqrt(d2[:, foot].min(1)) if foot.any() else np.zeros(m, dtype=np.float32)
        df = np.where(np.isfinite(df), df, 0)
        order = np.argsort(np.argsort(ya)); yrank = order / max(m - 1, 1)
        feats[a:b, 0] = xa; feats[a:b, 1] = ya; feats[a:b, 2] = dall; feats[a:b, 3] = dh
        feats[a:b, 4] = df; feats[a:b, 5] = yrank
        cfeats[ci] = [m, int(hand.sum()), int(foot.sum()), xa.max() - xa.min(), ya.max() - ya.min(), ya.mean()]
    np.save(OUT / 'token_feats.npy', feats); np.save(OUT / 'climb_feats.npy', cfeats)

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
    print('splits:', stats[stats.usable == 1].split.value_counts().to_dict(), 'climbs:', climbs.split.value_counts().to_dict())
    print('grade dist:', stats[stats.usable == 1].grade_id.value_counts().sort_index().to_dict())
    print('angles top:', stats[stats.usable == 1].angle.value_counts().head(5).to_dict())

    climbs.drop(columns=['tokens', 'frames', 'description'], errors='ignore').to_parquet(OUT / 'climbs.parquet', index=False)
    stats.to_parquet(OUT / 'samples.parquet', index=False)
    grades.to_csv(OUT / 'difficulty_grades.csv', index=False)
    pd.DataFrame([dict(placement_id=p, **placements[p]) for p in pids_sorted]).to_csv(OUT / 'placements.csv', index=False)
    (OUT / 'build_log.json').write_text(json.dumps(dict(board=args.board, layout=args.layout, climbs=int(len(climbs)),
                                                        samples=int(len(stats)), usable=int(stats.usable.sum())), indent=2))


if __name__ == '__main__':
    main()
