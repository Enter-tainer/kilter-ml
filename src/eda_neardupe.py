"""Near-duplicate climbs by hold-set Jaccard overlap; check grade agreement of near-duplicate pairs.

Vectorized via posting lists + bincount (fast).
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'processed'


def main():
    tok = np.load(OUT / 'tokens.npz')
    off = tok['offsets']; pid = tok['placement']
    s = pd.read_parquet(OUT / 'samples.parquet')
    u = s[s.usable == 1]
    usable = np.sort(u.climb_idx.unique())
    print('usable climbs:', len(usable), 'usable samples:', len(u), flush=True)

    g2l = {int(c): i for i, c in enumerate(usable)}
    post = defaultdict(list)
    sets = []
    for ci in usable:
        a, b = off[ci], off[ci + 1]
        st = np.unique(pid[a:b])
        sets.append(st)
        for p in st:
            post[int(p)].append(g2l[int(ci)])
    posts = {p: np.asarray(v, dtype=np.int32) for p, v in post.items()}
    sizes = np.array([len(x) for x in sets], dtype=np.int32)
    n = len(usable)
    pairs = []
    ar = np.arange(n)
    for i, st in enumerate(sets):
        cand = np.concatenate([posts[int(p)] for p in st])
        cnt = np.bincount(cand, minlength=n)
        jac = cnt / (sizes[i] + sizes - cnt)
        js = np.where((jac >= 0.7) & (ar > i))[0]
        for j in js:
            pairs.append((i, j, float(jac[j]), int(cnt[j]), int(sizes[i]), int(sizes[j])))
    print('pairs J>=0.7:', len(pairs), flush=True)
    if not pairs:
        return
    pdf = pd.DataFrame(pairs, columns=['li', 'lj', 'jac', 'inter', 'ni', 'nj'])
    pdf['ci'] = usable[pdf.li.to_numpy()]; pdf['cj'] = usable[pdf.lj.to_numpy()]
    for th in [0.7, 0.8, 0.9, 1.0]:
        sub = pdf[pdf.jac >= th]
        clim = set(sub.ci) | set(sub.cj)
        print(f'  J>={th}: pairs={len(sub)} climbs involved={len(clim)} ({len(clim)/len(usable):.1%})', flush=True)

    g = u[['climb_idx', 'angle', 'difficulty_average']]
    ga = g.rename(columns={'climb_idx': 'ci', 'difficulty_average': 'gi'})
    gb = g.rename(columns={'climb_idx': 'cj', 'difficulty_average': 'gj'})
    m = pdf.merge(ga, on='ci').merge(gb, on=['cj', 'angle'])
    print('same-angle rows for J>=0.7 pairs:', len(m))
    if len(m):
        d = (m.gi - m.gj).abs()
        print('  |dgrade| mean %.2f median %.2f within1 %.2f within2 %.2f' % (
            d.mean(), d.median(), (d <= 1).mean(), (d <= 2).mean()))
    rng = np.random.default_rng(0)
    uu = u.reset_index(drop=True)
    idx = rng.integers(0, len(uu), size=(50000, 2))
    ctrl = np.abs(uu.difficulty_average.to_numpy()[idx[:, 0]] - uu.difficulty_average.to_numpy()[idx[:, 1]])
    print('  random same-angle |dgrade| mean %.2f' % ctrl.mean())


if __name__ == '__main__':
    main()
