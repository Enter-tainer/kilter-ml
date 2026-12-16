"""DINOv2 mask-aware patch-token mean features: pool the 8x8 patch tokens with the hold silhouette mask."""
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from transformers import Dinov2Model

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / 'data/processed_v2', ROOT / 'data/cross/tension/processed',
        ROOT / 'data/cross/tension10/processed', ROOT / 'data/cross/tension11/processed',
        ROOT / 'data/cross/decoy/processed', ROOT / 'data/cross/grasshopper/processed',
        ROOT / 'data/cross/soill/processed', ROOT / 'data/cross/touchstone/processed']
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
m = Dinov2Model.from_pretrained('facebook/dinov2-small').eval().to(dev)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

with torch.no_grad():
    for d in DIRS:
        z = np.load(d / 'hold_patches96_clean.npz')['rgb']
        mask = (np.abs(z.astype(np.int16) - 115).max(-1) > 12).astype(np.float32)  # [N,96,96]
        N = len(z)
        feats = []
        for i in range(0, N, 32):
            rgb = z[i:i+32]
            if torch.is_tensor(rgb):
                rgb = rgb.numpy()
            x = torch.from_numpy(rgb.transpose(0, 3, 1, 2).astype(np.float32) / 255.).to(dev)
            x = F.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
            x = (x - mean) / std
            hs = m(pixel_values=x).last_hidden_state[:, 1:, :]   # [B,64,384]
            B = hs.shape[0]
            hs = hs.view(B, 8, 8, -1)
            mk = torch.from_numpy(mask[i:i+32]).to(dev).unsqueeze(1)  # [B,1,96,96]
            mk = F.avg_pool2d(mk, kernel_size=12, stride=12).squeeze(1)  # [B,8,8]
            w = mk.reshape(B, 64)
            s = w.sum(1, keepdim=True)
            has = s > 1e-4
            # fallback to uniform mean for empty masks
            w = torch.where(has, w / s.clamp(min=1e-6), torch.full_like(w, 1.0 / 64))
            f = (hs.reshape(B, 64, -1) * w.unsqueeze(-1)).sum(1)
            feats.append(f.cpu().numpy())
        f = np.concatenate(feats).astype(np.float32)
        np.save(d / 'vision_dino_maskmean.npy', f)
        print(d.relative_to(ROOT), f.shape, 'empty fallback', int((mask.reshape(N, -1).sum(1) == 0).sum()), flush=True)
