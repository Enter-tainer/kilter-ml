import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

o = np.load('results/calibration_test_v2.npz')
p, b, y, asc = o['pred'], o['b'], o['y'], o['asc']
ae = np.abs(p - y)
ks = np.linspace(0.1, 4.0, 200)
nom = 1 - np.exp(-ks)
emp = np.array([(ae <= k * b).mean() for k in ks])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(nom, emp, color='#2563eb', lw=2, label='Laplace NLL head')
ax[0].plot([0, 1], [0, 1], '--', color='#888', lw=1, label='perfect')
ax[0].set_xlabel('nominal coverage'); ax[0].set_ylabel('empirical coverage')
ax[0].set_title('Kilter v2 test: uncertainty calibration')
ax[0].legend(); ax[0].grid(alpha=.3)
buckets = [(5, 10), (10, 25), (25, 100), (100, 1e9)]
names = ['5-10', '10-25', '25-100', '100+']
mae = [ae[(asc >= lo) & (asc < hi)].mean() for lo, hi in buckets]
mb = [b[(asc >= lo) & (asc < hi)].mean() for lo, hi in buckets]
x = np.arange(len(names))
ax[1].bar(x - 0.2, mae, 0.4, label='MAE', color='#dc2626')
ax[1].bar(x + 0.2, mb, 0.4, label='mean predicted scale b', color='#16a34a')
ax[1].set_xticks(x); ax[1].set_xticklabels(names); ax[1].set_xlabel('ascensionist_count bucket')
ax[1].set_title('Error vs learned scale by vote count')
ax[1].legend(); ax[1].grid(alpha=.3, axis='y')
fig.tight_layout()
fig.savefig('docs/figures/fig_calibration.png', dpi=150)
print('saved docs/figures/fig_calibration.png')
