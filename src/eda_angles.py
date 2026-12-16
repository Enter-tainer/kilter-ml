import numpy as np, pandas as pd
s = pd.read_parquet('data/processed/samples.parquet')
u = s[s.usable == 1].copy()
g = u.groupby('climb_idx')['difficulty_average']
n_ang = g.size()
print('usable rows per climb:', n_ang.value_counts().head(6).to_dict())
# within-climb std across angles (climb with >=2 angle rows)
w = u[u.climb_idx.isin(n_ang[n_ang >= 2].index)]
std = w.groupby('climb_idx')['difficulty_average'].std()
print('within-climb grade std (>=2 angles):', std.describe().round(3).to_dict())
# angle-pair deltas: same climb at 40 and another angle
p = u.pivot_table(index='climb_idx', columns='angle', values='difficulty_average', aggfunc='mean')
for a in [30, 35, 45, 50]:
    if a in p and 40 in p:
        d = (p[a] - p[40]).dropna()
        print(f'grade(angle={a}) - grade(40)  n={len(d)} mean={d.mean():.2f} std={d.std():.2f} '
              f'q10={d.quantile(.1):.2f} q90={d.quantile(.9):.2f}')
# correlation of grade with ascensionist_count... just stats
print('angle distribution usable:', u.angle.value_counts(normalize=True).round(3).head(8).to_dict())
print('climbs usable at only 40:', ((u[(u.angle == 40)].shape[0])))
