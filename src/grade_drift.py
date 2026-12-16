import sqlite3, numpy as np, pandas as pd

def load(path):
    con = sqlite3.connect(path)
    df = pd.read_sql_query('''select climb_uuid, angle, difficulty_average, display_difficulty,
                                     ascensionist_count, quality_average, updated_at
                              from board_climb_stats''', con)
    con.close()
    return df

a = load('data/kilter1.db'); b = load('data/new_kilter1.db')
print('rows', len(a), len(b))
m = a.merge(b, on=['climb_uuid', 'angle'], suffixes=('_oct', '_dec'))
print('shared (uuid,angle):', len(m), 'only old', len(a) - len(m), 'new', len(b) - len(m))

v = m[(m.difficulty_average_oct.notna()) & (m.difficulty_average_dec.notna())].copy()
v['d'] = v.difficulty_average_dec - v.difficulty_average_oct
v['dasc'] = v.ascensionist_count_dec.fillna(0) - v.ascensionist_count_oct.fillna(0)
print('\nshared with both diffs n=', len(v))
print('exact unchanged (|d|<1e-9): %.4f' % (v.d.abs() < 1e-9).mean())
for thr in [0.01, 0.1, 0.25, 0.5, 1.0, 2.0]:
    print(f'  |Δ| > {thr}: {(v.d.abs() > thr).mean():.4f}')
print('Δ mean %.4f median %.4f std %.4f' % (v.d.mean(), v.d.median(), v.d.std()))
print('|Δ| mean %.4f median %.4f p90 %.4f p99 %.4f max %.3f' % (v.d.abs().mean(), v.d.abs().median(), v.d.abs().quantile(.9), v.d.abs().quantile(.99), v.d.abs().max()))
print('signed quantiles', v.d.quantile([0.01, .05, .25, .5, .75, .95, .99]).round(3).to_dict())
print('direction: up %.3f down %.3f same %.3f' % ((v.d > 1e-9).mean(), (v.d < -1e-9).mean(), (v.d.abs() <= 1e-9).mean()))

print('\nΔasc (votes added between snapshots): mean %.2f median %.1f; rows with new votes>0 %.3f' % (v.dasc.mean(), v.dasc.median(), (v.dasc > 0).mean()))
for lo, hi in [(-99, 0.5), (0.5, 2.5), (2.5, 10.5), (10.5, 50.5), (50.5, 1e9)]:
    sel = (v.dasc >= lo) & (v.dasc < hi)
    if sel.sum() > 30:
        print(f'  Δasc∈[{lo},{hi}): n={int(sel.sum())}  mean|Δ|={v.d[sel].abs().mean():.3f}  meanΔ={v.d[sel].mean():+.3f}  frac_change={float((v.d[sel].abs()>1e-9).mean()):.3f}')

# by old vote count bucket
print('\nby old ascensionist_count:')
for lo, hi in [(0, 5), (5, 10), (10, 25), (25, 100), (100, 1e9)]:
    sel = (v.ascensionist_count_oct >= lo) & (v.ascensionist_count_oct < hi)
    if sel.sum() > 30:
        print(f'  asc_oct∈[{lo},{hi}): n={int(sel.sum())} mean|Δ|={v.d[sel].abs().mean():.3f} frac_change={float((v.d[sel].abs()>1e-9).mean()):.3f}')

# by grade bucket
v['g'] = np.rint(v.difficulty_average_oct).astype(int)
print('\nby grade id (rounded old):')
for g, sub in v[(v.g.between(10, 33))].groupby(v.g // 2 * 2):
    if len(sub) > 100:
        print(f'  grade~{g}: n={len(sub):6d} meanΔ={sub.d.mean():+.3f} mean|Δ|={sub.d.abs().mean():.3f} frac_change={(sub.d.abs()>1e-9).mean():.3f}')

# by angle
print('\nby angle:')
for ang, sub in v.groupby('angle'):
    if len(sub) > 200:
        print(f'  {ang:2d}° n={len(sub):6d} meanΔ={sub.d.mean():+.3f} mean|Δ|={sub.d.abs().mean():.3f} frac_change={(sub.d.abs()>1e-9).mean():.3f}')

# quality_average change
vv = m[m.quality_average_oct.notna() & m.quality_average_dec.notna()].copy()
if len(vv):
    vv['dq'] = vv.quality_average_dec - vv.quality_average_oct
    print('\nquality_average: n=%d frac_change=%.3f mean|Δq|=%.3f meanΔq=%+.3f' % (len(vv), (vv.dq.abs() > 1e-9).mean(), vv.dq.abs().mean(), vv.dq.mean()))

# updated_at recency: how many Dec rows updated after Oct snapshot? (updated_at comparison)
print('\nupdated_at ranges oct:', a.updated_at.min(), a.updated_at.max())
print('updated_at ranges dec:', b.updated_at.min(), b.updated_at.max())
print('dec rows updated after 2026-10-04: %.3f' % (b.updated_at > '2026-10-04').mean())
print('stats rows with asc>=5 in dec: %.3f' % (b.ascensionist_count >= 5).mean())

# grade_id rounding changes: fraction where rounded grade differs
v['go'] = np.rint(v.difficulty_average_oct); v['gn'] = np.rint(v.difficulty_average_dec)
print('\nrounded grade changes: %.4f of shared rows; among them up %.3f down %.3f' % (
    (v.go != v.gn).mean(), (v.gn > v.go)[v.go != v.gn].mean(), (v.gn < v.go)[v.go != v.gn].mean()))