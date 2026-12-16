"""Create an 'unseen holds' OOD split: hold out 10% of placement ids.

A climb is 'ood' if it uses >=1 held-out placement. Train excludes all climbs that touch a
held-out placement (so the model truly never sees those hold ids); val/test stay the normal split.
Also saves per-climb heldout count to data/processed/ood_flags.parquet.

Outputs:
  data/processed/ood_flags.parquet : climb_idx, ood_n (number of held-out holds), ood (bool)
  data/processed/ood_placements.npy: bool[692] held-out placement indices (into sorted placement list)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'processed'


def main():
    import sys
    frac = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    climbs = pd.read_parquet(OUT / 'climbs.parquet')
    tok = np.load(OUT / 'tokens.npz')
    off = tok['offsets']; pid = tok['placement']
    n_p = pid.max() + 1
    rng = np.random.default_rng(7)
    held = np.zeros(n_p, dtype=bool)
    held[rng.choice(n_p, size=max(1, round(frac * n_p)), replace=False)] = True
    np.save(OUT / 'ood_placements.npy', held)

    ood_n = np.zeros(len(climbs), dtype=np.int32)
    for ci in range(len(climbs)):
        a, b = off[ci], off[ci + 1]
        ood_n[ci] = int(held[pid[a:b]].sum())
    flags = pd.DataFrame({'climb_idx': np.arange(len(climbs)), 'ood_n': ood_n,
                          'ood': (ood_n > 0).astype(int)})
    flags.to_parquet(OUT / 'ood_flags.parquet', index=False)
    print('held-out placements:', int(held.sum()), '/', n_p)
    print('climbs touching held-out:', int((ood_n > 0).sum()), '/', len(climbs))
    s = pd.read_parquet(OUT / 'samples.parquet')
    m = s.usable.eq(1)
    ood_fl = flags.set_index('climb_idx').ood
    print('usable samples (asc>=5) on ood climbs:',
          int((m & s.climb_idx.map(ood_fl).eq(1)).sum()))


if __name__ == '__main__':
    main()
