from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / 'data/cross/tension_images/product_sizes_layouts_sets'
OUT = ROOT / 'data/cross/tension/processed'
W, H = 1080, 1755
canvas = np.zeros((H, W, 4), dtype=np.float32)
for i in range(1, 5):
    a = np.array(Image.open(IMG / f'{i}.png').convert('RGBA'), dtype=np.float32) / 255.0
    aa = a[..., 3:4]
    canvas[..., :3] = a[..., :3] * aa + canvas[..., :3] * (1 - aa)
    canvas[..., 3:4] = aa + canvas[..., 3:4] * (1 - aa)

plc = pd.read_csv(OUT / 'placements.csv')
S = 96  # crop px ~ 8.5 in
patches = np.zeros((len(plc), S, S, 3), dtype=np.uint8)
alphas = np.zeros((len(plc), S, S), dtype=np.uint8)
for i, r in plc.iterrows():
    px = int(round(r.x / 96.0 * W)); py = int(round((156.0 - r.y) / 156.0 * H))
    x0 = px - S // 2; y0 = py - S // 2
    # pad if needed
    sub = np.zeros((S, S, 4), dtype=np.float32)
    xs0, ys0 = max(0, x0), max(0, y0); xs1, ys1 = min(W, x0 + S), min(H, y0 + S)
    sub[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = canvas[ys0:ys1, xs0:xs1]
    a = sub[..., 3:4]
    rgb = sub[..., :3] * a + 0.45 * (1 - a)  # composite over neutral gray
    patches[i] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    alphas[i] = (a[..., 0] * 255).astype(np.uint8)
np.savez_compressed(OUT / 'hold_patches96.npz', rgb=patches, alpha=alphas, placement_id=plc.placement_id.to_numpy())
print('patches', patches.shape, 'alpha coverage mean', round(float((alphas > 25).mean()), 3))

# contact sheet: 20 random placements, 5 cols
rng = np.random.default_rng(0); sel = rng.choice(len(plc), 20, replace=False)
sheet = Image.new('RGB', (5 * S, 4 * S), (30, 30, 30))
for k, i in enumerate(sel):
    sheet.paste(Image.fromarray(patches[i]), ((k % 5) * S, (k // 5) * S))
sheet.save(ROOT / 'scratch/tension_patch_sheet.png')
print('sheet saved; sample placements:', plc.iloc[sel[:5]][['placement_id', 'set_id', 'x', 'y']].to_dict('records'))