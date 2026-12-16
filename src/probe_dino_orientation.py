"""Probe whether frozen DINOv2/DINOv3 mask-pooled features encode hold orientation.
Rotates Kilter hold patches by 0/90/180/270 degrees and measures (a) linear-probe 4-way
orientation accuracy on held-out hold instances, (b) cosine similarity drop under rotation.
"""
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from transformers import Dinov2Model
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from dino3_feats import load_dino3
import json

ROOT = Path(__file__).resolve().parents[1]
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
rgb = np.load(ROOT / 'data/processed_v2/hold_patches96_clean.npz')['rgb']
mask = (np.abs(rgb.astype(np.int16) - 115).max(-1) > 12)
valid = np.where(mask.reshape(len(rgb), -1).sum(1) > 50)[0]
rng = np.random.default_rng(0)
sel = rng.choice(valid, size=min(180, len(valid)), replace=False)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def extract(model, kind, imgs):
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 32):
            x = torch.from_numpy(imgs[i:i + 32].transpose(0, 3, 1, 2).astype(np.float32) / 255.).to(dev)
            x = F.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
            x = (x - mean) / std
            hs = model(pixel_values=x).last_hidden_state
            B = hs.shape[0]
            mb = (np.abs(imgs[i:i + 32].astype(np.int16) - 115).max(-1) > 12).astype(np.float32)
            m = torch.from_numpy(mb).to(dev).unsqueeze(1)
            if kind == 'dino2':
                tok = hs[:, 1:]
                w = F.avg_pool2d(m, kernel_size=12, stride=12).squeeze(1).reshape(B, 64)
            else:
                tok = hs[:, 5:]
                w = F.adaptive_avg_pool2d(m, (7, 7)).squeeze(1).reshape(B, 49)
            s = w.sum(1, keepdim=True)
            w = torch.where(s > 1e-4, w / s.clamp(min=1e-6), torch.full_like(w, 1.0 / w.shape[1]))
            out.append(((tok * w.unsqueeze(-1)).sum(1)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


models = [('dino2', Dinov2Model.from_pretrained('facebook/dinov2-small').eval().to(dev)),
          ('dino3', load_dino3().to(dev))]
# rotation order: 0, 90, 180, 270 deg; each block = [N holds] for one rotation
res = {}
for name, model in models:
    feats = []
    for k in range(4):
        rot = np.rot90(rgb[sel], k, axes=(1, 2)).copy()
        # masks rotate with them
        global mask_rot
        feats.append(extract(model, name, rot))
    F_all = np.stack(feats, 1)  # [N,4,D]
    # linear probe, split by hold id so no held-out hold appears in train
    X = F_all.reshape(-1, F_all.shape[-1]); y = np.tile(np.arange(4), len(sel)); groups = np.repeat(np.arange(len(sel)), 4)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0).split(X, y, groups))
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(X[tr]), y[tr])
    acc = float((clf.predict(sc.transform(X[te])) == y[te]).mean())
    # cosine similarity of same orientation vs rotated, features centered per dimension
    Fc = F_all - F_all.reshape(-1, F_all.shape[-1]).mean(0, keepdims=True)
    Fc = Fc / (np.linalg.norm(Fc, axis=-1, keepdims=True) + 1e-8)
    same = float(np.mean([(Fc[:, i] * Fc[:, i]).sum(1).mean() for i in range(4)]))
    diff = float(np.mean([(Fc[:, i] * Fc[:, j]).sum(1).mean() for i in range(4) for j in range(4) if i != j]))
    res[name] = dict(n_holds=len(sel), orientation_4way_acc_grouped=round(acc, 4), same_rot_cos=round(same, 4),
                     diff_rot_cos=round(diff, 4), dim=int(F_all.shape[-1]))
print(json.dumps(res, indent=2))
(ROOT / 'results/dino_orientation_probe.json').write_text(json.dumps(res, indent=2))
