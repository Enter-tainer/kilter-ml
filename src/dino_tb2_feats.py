"""DINOv2-small CLS features for TB2 clean hold patches (layouts 10/11)."""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import Dinov2Model

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', type=int, required=True)
    args = ap.parse_args()
    OUT = ROOT / f'data/cross/tension{args.layout}/processed'
    d = np.load(OUT / 'hold_patches96_clean.npz')
    rgb = d['rgb']; pids = d['placement_id']
    m = Dinov2Model.from_pretrained('facebook/dinov2-small').eval()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); m = m.to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    feats = []
    with torch.no_grad():
        for i in range(0, len(rgb), 32):
            batch = rgb[i:i + 32].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
            x = torch.from_numpy(batch).to(dev)
            x = torch.nn.functional.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
            x = (x - mean) / std
            o = m(pixel_values=x)
            feats.append(o.last_hidden_state[:, 0].cpu().numpy())
    feats = np.concatenate(feats).astype(np.float32)
    np.save(OUT / 'vision_dino.npy', feats)
    print('layout', args.layout, 'dino feats', feats.shape, 'n_pids', len(pids),
          'norm mean', round(float(np.linalg.norm(feats, axis=1).mean()), 2),
          'nan', int(np.isnan(feats).sum()))


if __name__ == '__main__':
    main()
