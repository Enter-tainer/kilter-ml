"""Aggregate experiment results by tag (mean ± std over seeds). Reads results/json/*.json + legacy runs.csv."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rows = []
jdir = ROOT / 'results' / 'json'
if jdir.is_dir():
    for p in jdir.glob('*.json'):
        rows.append(json.loads(p.read_text()))
csvp = ROOT / 'results' / 'runs.csv'
if csvp.exists():
    try:
        old = pd.read_csv(csvp)
        for r in old.to_dict('records'):
            if not any(x.get('tag') == r.get('tag') and x.get('seed') == r.get('seed') and
                       abs(x.get('test_mae', -1) - r.get('test_mae', -2)) < 1e-9 for x in rows):
                rows.append(r)
    except Exception as e:  # mixed-schema csv is tolerated; json dir is the source of truth
        print('(warn) could not read runs.csv:', e)
df = pd.DataFrame(rows)
cols = ['val_mae', 'val_within1_v', 'test_mae', 'test_within1_id', 'test_exact_v', 'test_within1_v',
        'params', 'sec']
g = df.groupby('tag')[cols].agg(['mean', 'std', 'count'])
for tag, row in g.iterrows():
    n = int(row[('val_mae', 'count')])
    def fmt(c, dec=3):
        m = row[(c, 'mean')]; s = row[(c, 'std')]
        return f'{m:.{dec}f}' + (f'±{s:.{dec}f}' if n > 1 and s == s else '')
    print(f"{tag:26s} n={n}  valMAE {fmt('val_mae')}  val±1V {fmt('val_within1_v')}  "
          f"testMAE {fmt('test_mae')}  test±1V {fmt('test_within1_v')}  exactV {fmt('test_exact_v')}  "
          f"params {row[('params','mean')]/1e6:.2f}M  {row[('sec','mean')]:.0f}s")
