"""Extract DINOv2 patch-token mean features (excluding CLS) as an alternative to CLS features."""
from pathlib import Path
import numpy as np, torch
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
        rgb = np.load(d / 'hold_patches96_clean.npz')['rgb']
        fs = []
        for i in range(0, len(rgb), 32):
            x = torch.from_numpy(rgb[i:i+32].transpose(0, 3, 1, 2).astype(np.float32) / 255.).to(dev)
            x = torch.nn.functional.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
            x = (x - mean) / std
            hs = m(pixel_values=x).last_hidden_state
            fs.append(hs[:, 1:].mean(1).cpu().numpy())
        f = np.concatenate(fs).astype(np.float32)
        np.save(d / 'vision_dino_patchmean.npy', f)
        print(d.relative_to(ROOT), f.shape, flush=True)
