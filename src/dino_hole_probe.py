"""Probe whether DINOv2's hold-size information survives occluding the central bolt/screw hole."""
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from transformers import Dinov2Model
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
m = Dinov2Model.from_pretrained('facebook/dinov2-small').eval().to(dev)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def dino_cls(rgb):
    out = []
    with torch.no_grad():
        for i in range(0, len(rgb), 32):
            x = torch.from_numpy(rgb[i:i+32].transpose(0, 3, 1, 2).astype(np.float32) / 255.).to(dev)
            x = F.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
            x = (x - mean) / std
            out.append(m(pixel_values=x).last_hidden_state[:, 0].cpu().numpy())
    return np.concatenate(out)


def cv_r2(X, y):
    kf = KFold(5, shuffle=True, random_state=0); pr = np.zeros_like(y)
    for tr, te in kf.split(X):
        pr[te] = Ridge(alpha=10).fit(X[tr], y[tr]).predict(X[te])
    return float(1 - ((pr - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


for name, d in [('kilter', ROOT / 'data/processed_v2'), ('grasshopper', ROOT / 'data/cross/grasshopper/processed'),
                ('tension', ROOT / 'data/cross/tension/processed')]:
    rgb = np.load(d / 'hold_patches96_clean.npz')['rgb']
    feats = np.load(d / 'hold_size_feats.npy')
    ok = feats[:, 0] > 0
    y = np.log(np.maximum(feats[ok, 1], 0.1))
    orig = np.load(d / 'vision_dino.npy')[ok]
    print(f'{name}: original DINO CLS -> log size R2 {cv_r2(orig, y):.3f}', flush=True)
    yy, xx = np.mgrid[0:96, 0:96]
    for r in [6, 10, 14, 18]:
        disk = (yy - 48) ** 2 + (xx - 48) ** 2 <= r * r
        occ = rgb.copy(); occ[:, disk] = 115
        f = dino_cls(occ)[ok]
        print(f'  occlude centre disk r={r}px: R2 {cv_r2(f, y):.3f}', flush=True)
    # also remove everything except a central disk (hole+small area around it)
    for r in [4, 8, 12]:
        disk = (yy - 48) ** 2 + (xx - 48) ** 2 <= r * r
        hole = np.full_like(rgb, 115); hole[:, disk] = rgb[:, disk]
        f = dino_cls(hole)[ok]
        print(f'  ONLY centre disk r={r}px: R2 {cv_r2(f, y):.3f}', flush=True)
