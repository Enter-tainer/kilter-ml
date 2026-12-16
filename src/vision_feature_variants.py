"""Build extra vision feature variants:
1) vision_dino_cls_mask.npy = concat(DINOv2 CLS, DINOv2 maskmean) 768-d
2) vision_dino_gray_cls.npy / vision_dino_gray_maskmean.npy = DINOv2 on grayscale (color-removed) patches
3) vision_hybrid_pca128.npy = PCA-128 of board-z-normalized concat(DINOv2+DINOv3 maskmean) fit excluding grasshopper
"""
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from transformers import Dinov2Model
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / 'data/processed_v2', ROOT / 'data/cross/tension/processed',
        ROOT / 'data/cross/tension10/processed', ROOT / 'data/cross/tension11/processed',
        ROOT / 'data/cross/decoy/processed', ROOT / 'data/cross/grasshopper/processed',
        ROOT / 'data/cross/soill/processed', ROOT / 'data/cross/touchstone/processed']

# 1) concat CLS+maskmean
for d in DIRS:
    a = np.load(d / 'vision_dino.npy'); b = np.load(d / 'vision_dino_maskmean.npy')
    np.save(d / 'vision_dino_cls_mask.npy', np.concatenate([a, b], 1).astype(np.float32))
print('saved cls_mask concat')

# 2) grayscale DINOv2 features
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
m = Dinov2Model.from_pretrained('facebook/dinov2-small').eval().to(dev)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
with torch.no_grad():
    for d in DIRS:
        z = np.load(d / 'hold_patches96_clean.npz')['rgb']
        mask = (np.abs(z.astype(np.int16) - 115).max(-1) > 12).astype(np.float32)
        N = len(z); cl, mm = [], []
        for i in range(0, N, 32):
            x = torch.from_numpy(z[i:i+32].transpose(0, 3, 1, 2).astype(np.float32) / 255.).to(dev)
            gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
            # keep gray background at gray 115/255 -> same luminance; replicate to 3 channels
            xg = gray.repeat(1, 3, 1, 1)
            xg = F.interpolate(xg, size=(112, 112), mode='bilinear', align_corners=False)
            xg = (xg - mean) / std
            hs = m(pixel_values=xg).last_hidden_state
            B = hs.shape[0]
            cl.append(hs[:, 0].cpu().numpy())
            tok = hs[:, 1:].view(B, 8, 8, -1)
            mk = torch.from_numpy(mask[i:i+32]).to(dev).unsqueeze(1)
            w = F.avg_pool2d(mk, kernel_size=12, stride=12).squeeze(1).reshape(B, 64)
            s = w.sum(1, keepdim=True)
            w = torch.where(s > 1e-4, w / s.clamp(min=1e-6), torch.full_like(w, 1.0 / 64))
            mm.append((tok.reshape(B, 64, -1) * w.unsqueeze(-1)).sum(1).cpu().numpy())
        np.save(d / 'vision_dino_gray_cls.npy', np.concatenate(cl).astype(np.float32))
        np.save(d / 'vision_dino_gray_maskmean.npy', np.concatenate(mm).astype(np.float32))
        print(d.relative_to(ROOT), N, 'saved gray cls/maskmean', flush=True)

# 3) PCA of hybrid concat maskmean, fit on boards != grasshopper (idx 5)
def board_znorm(x):
    return (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-5)

data = [board_znorm(np.concatenate([np.load(d / 'vision_dino_maskmean.npy'),
                                     np.load(d / 'vision_dino3_maskmean.npy')], 1)).astype(np.float32) for d in DIRS]
train = np.concatenate([data[i] for i in range(len(DIRS)) if i != 5], 0)
pca = PCA(n_components=128, random_state=0).fit(train)
print('PCA128 hybrid explained var', float(pca.explained_variance_ratio_.sum()))
for i, d in enumerate(DIRS):
    np.save(d / 'vision_hybrid_pca128.npy', pca.transform(data[i]).astype(np.float32))
print('saved hybrid PCA128 features')
