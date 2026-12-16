"""Build data/processed_v2_time_mlm: MLM pretraining view restricted to climbs published before 2025."""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'data/processed_v2'; DST = ROOT / 'data/processed_v2_time_mlm'
DST.mkdir(exist_ok=True)
for f in ['tokens.npz', 'token_feats.npy', 'climb_feats.npy', 'placements.csv', 'difficulty_grades.csv', 'samples.parquet']:
    d = DST / f
    if d.exists() or d.is_symlink():
        d.unlink()
    d.symlink_to(SRC / f)
c = pd.read_parquet(SRC / 'climbs.parquet')
y = pd.to_datetime(c.published_at, format='ISO8601', utc=True).dt.year
c['split'] = np.where(y < 2025, 'train', 'test')  # MLMClimbs keeps split != 'test'
c.to_parquet(DST / 'climbs.parquet', index=False)
print('MLM temporal climbs kept:', int((c.split != 'test').sum()), 'excluded:', int((c.split == 'test').sum()))
