from pathlib import Path
from collections import deque
import numpy as np, pandas as pd, torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/cross/tension/processed'
d = np.load(OUT / 'hold_patches96.npz')
rgb = d['rgb']; alpha = d['alpha']; pids = d['placement_id']

# keep only alpha component connected to the crop centre (±) to remove neighbour-hold intrusions
def clean(i):
    a = (alpha[i] > 25).astype(np.uint8)
    S = a.shape[0]
    # seed: pixels within 12px of centre that are foreground; fall back to largest component
    yy, xx = np.mgrid[0:S, 0:S]
    seeds = np.argwhere((a > 0) & (((yy - S // 2) ** 2 + (xx - S // 2) ** 2) < 14 ** 2))
    keep = np.zeros_like(a)
    if len(seeds):
        # BFS from seeds
        q = deque(map(tuple, seeds)); keep[tuple(seeds.T)] = 1
        while q:
            y, x = q.popleft()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < S and 0 <= nx < S and a[ny, nx] and not keep[ny, nx]:
                    keep[ny, nx] = 1; q.append((ny, nx))
    if keep.sum() < 30:
        # fallback: largest connected component
        seen = np.zeros_like(a); best = []
        for y0, x0 in np.argwhere(a):
            if seen[y0, x0]: continue
            comp = [(y0, x0)]; seen[y0, x0] = 1; qq = deque([(y0, x0)])
            while qq:
                y, x = qq.popleft()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < S and 0 <= nx < S and a[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = 1; qq.append((ny, nx)); comp.append((ny, nx))
            if len(comp) > len(best): best = comp
        keep[:] = 0
        if best:
            ys, xs = zip(*best); keep[np.array(ys), np.array(xs)] = 1
    return keep

clean_rgb = rgb.astype(np.float32)
for i in range(len(rgb)):
    k = clean(i)
    m = k == 0
    clean_rgb[i][m] = 115
np.savez_compressed(OUT / 'hold_patches96_clean.npz', rgb=clean_rgb.astype(np.uint8), placement_id=pids)
sheet = Image.new('RGB', (5 * 96, 4 * 96), (30, 30, 30))
rng = np.random.default_rng(0); sel = rng.choice(len(rgb), 20, replace=False)
for k, i in enumerate(sel):
    sheet.paste(Image.fromarray(clean_rgb[i].astype(np.uint8)), ((k % 5) * 96, (k // 5) * 96))
sheet.save(ROOT / 'scratch/tension_patch_sheet_clean.png')
print('cleaned patches saved')

# DINOv2-small features
from transformers import Dinov2Model
m = Dinov2Model.from_pretrained('facebook/dinov2-small').eval()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); m = m.to(dev)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
feats = []
with torch.no_grad():
    for i in range(0, len(clean_rgb), 32):
        batch = clean_rgb[i:i + 32].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        x = torch.from_numpy(batch).to(dev)
        x = torch.nn.functional.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
        x = (x - mean) / std
        o = m(pixel_values=x)
        feats.append(o.last_hidden_state[:, 0].cpu().numpy())
feats = np.concatenate(feats).astype(np.float32)
np.save(OUT / 'vision_dino.npy', feats)
print('dino feats', feats.shape, 'norm', round(float(np.linalg.norm(feats, axis=1).mean()), 2))
# nearest-neighbor qualitative check
fn = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
sim = fn @ fn.T; np.fill_diagonal(sim, -1)
sel = rng.choice(len(feats), 6, replace=False)
grid = Image.new('RGB', (5 * 96, 6 * 96), (30, 30, 30))
for r, i in enumerate(sel):
    nn = np.argsort(sim[i])[-4:][::-1]
    for c, j in enumerate([i] + list(nn)):
        grid.paste(Image.fromarray(clean_rgb[j].astype(np.uint8)), (c * 96, r * 96))
grid.save(ROOT / 'scratch/tension_vision_nn.png')
print('nn sheet saved; sel', sel)