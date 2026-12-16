"""Create data/processed_v2_time: temporal split (train/val = old climbs, test = climbs published >= 2025).

Rows with missing published_at are put in split='drop' (excluded). fp groups kept within one split.
"""
import shutil
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'data/processed_v2'
DST = ROOT / 'data/processed_v2_time'
DST.mkdir(exist_ok=True)
for f in ['tokens.npz', 'token_feats.npy', 'climb_feats.npy', 'climbs.parquet', 'placements.csv', 'difficulty_grades.csv']:
    d = DST / f
    if d.exists() or d.is_symlink():
        d.unlink()
    d.symlink_to(SRC / f)

s = pd.read_parquet(SRC / 'samples.parquet')
c = pd.read_parquet(SRC / 'climbs.parquet')[['climb_idx', 'fp', 'published_at']].copy()
c['pub_year'] = pd.to_datetime(c.published_at, format='ISO8601', utc=True).dt.year
ci2year = c.set_index('climb_idx')['pub_year'].to_dict()
ci2fp = c.set_index('climb_idx')['fp'].to_dict()
s['pub_year'] = s.climb_idx.map(ci2year)
s['fp'] = s.climb_idx.map(ci2fp)

label_ok = (s.label_valid == 1) & (s.ascensionist_count >= 5)
new_split = np.array(['drop'] * len(s), dtype=object)
old_ok = label_ok & (s.pub_year < 2025)
# group fp -> train/val (90/10) among old climbs with usable rows
old_groups = np.array(sorted(set(s.loc[old_ok, 'fp'].dropna())))
rng = np.random.default_rng(42)
perm = rng.permutation(len(old_groups))
n_val = int(0.1 * len(old_groups))
val_groups = set(old_groups[perm[:n_val]])
row_old_val = old_ok & s.fp.isin(val_groups)
new_split[old_ok & ~row_old_val] = 'train'
new_split[row_old_val] = 'val'
new_split[label_ok & (s.pub_year >= 2025)] = 'test'
s['split'] = new_split
s.drop(columns=['pub_year', 'fp']).to_parquet(DST / 'samples.parquet', index=False)
print('splits counts:', s.split.value_counts().to_dict())
for sp in ['train', 'val', 'test']:
    sub = s[s.split == sp]
    print(sp, 'rows', len(sub), 'climbs', sub.climb_idx.nunique(), 'mean grade %.2f' % sub.difficulty_average.mean(),
          'years', sub.climb_idx.map(ci2year).value_counts().sort_index().to_dict())
