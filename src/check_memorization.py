"""Memorization / leakage diagnostics for the final model predictions.

1. train vs val vs test MAE  (a memorizing model would show much lower train error)
2. test rows split by whether a near-duplicate climb (Jaccard>=0.7 or >=0.6 hold sets) exists in train
   -- if the score is driven by memorising near-duplicate climbs, leaked rows would be much better
3. per-climb multiplicity: rows from climbs with all-holds-id unique etc.
"""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'processed'
PRED = ROOT / 'results' / 'preds_final_s0.npz'


def jaccard_neighbors(usable, off, pid, threshold=0.7):
    g2l = {int(c): i for i, c in enumerate(usable)}
    post = defaultdict(list); sets = []
    for ci in usable:
        a, b = off[ci], off[ci + 1]
        st = np.unique(pid[a:b]); sets.append(st)
        for p in st: post[int(p)].append(g2l[int(ci)])
    posts = {p: np.asarray(v, dtype=np.int32) for p, v in post.items()}
    sizes = np.array([len(x) for x in sets]); n = len(usable); ar = np.arange(n)
    # map local -> list of neighbor local ids above threshold
    nb = defaultdict(list)
    for i, st in enumerate(sets):
        cand = np.concatenate([posts[int(p)] for p in st])
        cnt = np.bincount(cand, minlength=n)
        jac = cnt / (sizes[i] + sizes - cnt)
        js = np.where((jac >= threshold) & (ar > i))[0]
        for j in js:
            nb[int(usable[i])].append((int(usable[j]), float(jac[j])))
            nb[int(usable[j])].append((int(usable[i]), float(jac[j])))
    return nb


def main():
    tok = np.load(OUT / 'tokens.npz'); off = tok['offsets']; pid = tok['placement']
    s = pd.read_parquet(OUT / 'samples.parquet')
    climbs = pd.read_parquet(OUT / 'climbs.parquet')
    pr = np.load(PRED)
    split_of_climb = climbs.split.to_numpy()

    for sn in ['train', 'val', 'test']:
        p = pr[f'{sn}_pred']; y = pr[f'{sn}_y']
        ae = np.abs(p - y)
        pid_ = np.clip(np.rint(p), 10, 33).astype(int); tid = np.clip(np.rint(y), 10, 33).astype(int)
        print(f'{sn:5s} n={len(y):6d}  MAE {ae.mean():.4f}  within±1id {np.mean(np.abs(pid_-tid)<=1):.4f}')

    # train/test closeness
    usable_train = np.sort(np.unique(pr['train_climb_idx']))
    usable_test = np.sort(np.unique(pr['test_climb_idx']))
    print('train climbs', len(usable_train), 'test climbs', len(usable_test))
    for th in [0.7, 0.6]:
        nb = jaccard_neighbors(np.sort(np.unique(np.concatenate([usable_train, usable_test]))), off, pid, th)
        train_set = set(int(x) for x in usable_train)
        test_ci = pr['test_climb_idx']; ae = np.abs(pr['test_pred'] - pr['test_y'])
        has_train_nb = np.array([any(j in train_set for j, _ in nb.get(int(ci), [])) for ci in test_ci])
        print(f'J>={th}: test rows whose climb has a train near-dupe: {has_train_nb.sum()}/{len(has_train_nb)} '
              f'({has_train_nb.mean():.3%})  MAE leaked {ae[has_train_nb].mean() if has_train_nb.any() else float("nan"):.4f} '
              f'vs non-leaked {ae[~has_train_nb].mean():.4f}')


if __name__ == '__main__':
    main()
