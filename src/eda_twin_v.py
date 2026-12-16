"""Twin-climb ceiling in V-grade terms: take near-identical climbs (Jaccard>=0.7 hold sets),
same angle, and ask how often their community grades agree exactly / within 1 V."""
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path('data/processed')
tok = np.load(OUT / 'tokens.npz'); off = tok['offsets']; pid = tok['placement']
s = pd.read_parquet(OUT / 'samples.parquet'); u = s[s.usable == 1]
g = pd.read_csv(OUT / 'difficulty_grades.csv'); g['v'] = g['v_grade'].str.extract(r'V(\d+)')[0].astype(int)
mp = dict(zip(g.difficulty, g.v))

from collections import defaultdict
usable = np.sort(u.climb_idx.unique()); g2l = {int(c): i for i, c in enumerate(usable)}
post = defaultdict(list); sets = []
for ci in usable:
    a, b = off[ci], off[ci+1]; st = np.unique(pid[a:b]); sets.append(st)
    for p in st: post[int(p)].append(g2l[int(ci)])
posts = {p: np.asarray(v, dtype=np.int32) for p, v in post.items()}
sizes = np.array([len(x) for x in sets]); n = len(usable)
pairs = []; ar = np.arange(n)
for i, st in enumerate(sets):
    cand = np.concatenate([posts[int(p)] for p in st])
    cnt = np.bincount(cand, minlength=n)
    jac = cnt / (sizes[i] + sizes - cnt)
    for j in np.where((jac >= 0.7) & (ar > i))[0]:
        pairs.append((usable[i], usable[j], jac[j]))
pdf = pd.DataFrame(pairs, columns=['ci', 'cj', 'jac'])
gg = u[['climb_idx', 'angle', 'difficulty_average']]
m = pdf.merge(gg.rename(columns={'climb_idx': 'ci', 'difficulty_average': 'gi'}), on='ci') \
       .merge(gg.rename(columns={'climb_idx': 'cj', 'difficulty_average': 'gj'}), on=['cj', 'angle'])
for name, d in [('near-dupe J>=0.7 same angle', m)]:
    vi = np.array([mp[int(round(x))] for x in d.gi]); vj = np.array([mp[int(round(x))] for x in d.gj])
    print(name, 'n pairs', len(d))
    print('  exactV %.3f  withinV±1 %.3f  mean|dV| %.2f  mean|did| %.2f' % (
        (vi == vj).mean(), (np.abs(vi-vj) <= 1).mean(), np.abs(vi-vj).mean(), np.abs(d.gi-d.gj).mean()))
# within-climb same climb different angle: how much does grade move per 5 deg step?
u2 = u.sort_values(['climb_idx', 'angle'])
dd = u2.groupby('climb_idx').difficulty_average.diff().dropna()
print('same climb adjacent-angle |did| mean %.2f median %.2f' % (dd.abs().mean(), dd.abs().median()))
