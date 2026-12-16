"""Tight-crop (mask-bbox-normalized) DINOv2 features: shape without absolute scale; pair with scale FiLM."""
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from transformers import Dinov2Model

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / 'data/processed_v2', ROOT / 'data/cross/tension/processed',
        ROOT / 'data/cross/tension10/processed', ROOT / 'data/cross/tension11/processed',
        ROOT / 'data/cross/decoy/processed', ROOT / 'data/cross/grasshopper/processed',
        ROOT / 'data/cross/soill/processed', ROOT / 'data/cross/touchstone/processed']


def tight_crop(rgb, mask, S=96, margin=1.25):
    N = len(rgb)
    out = np.full((N, S, S, 3), 115, dtype=np.uint8)
    out_mask = np.zeros((N, S, S), dtype=np.float32)
    for i in range(N):
        m = mask[i]
        if not m.any():
            out[i] = rgb[i]
            continue
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        cy = (y0 + y1) // 2; cx = (x0 + x1) // 2
        side = int(np.ceil(max(y1 - y0, x1 - x0) * margin))
        side = max(side, 8)
        h = side // 2
        ys0, ys1 = cy - h, cy - h + side
        xs0, xs1 = cx - h, cx - h + side
        # extract with gray padding
        crop = np.full((side, side, 3), 115, dtype=np.uint8)
        crop_m = np.zeros((side, side), dtype=np.float32)
        sy0, sy1 = max(0, ys0), min(S, ys1); sx0, sx1 = max(0, xs0), min(S, xs1)
        if sy1 > sy0 and sx1 > sx0:
            crop[sy0 - ys0:sy1 - ys0, sx0 - xs0:sx1 - xs0] = rgb[i, sy0:sy1, sx0:sx1]
            crop_m[sy0 - ys0:sy1 - ys0, sx0 - xs0:sx1 - xs0] = mask[i, sy0:sy1, sx0:sx1]
        out[i] = np.array(torch.nn.functional.interpolate(
            torch.from_numpy(crop.transpose(2, 0, 1).astype(np.float32) / 255.)[None],
            size=(S, S), mode='bilinear', align_corners=False)[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        out_mask[i] = torch.nn.functional.interpolate(
            torch.from_numpy(crop_m[None, None]), size=(S, S), mode='bilinear', align_corners=False)[0, 0].numpy()
    return out, out_mask


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m = Dinov2Model.from_pretrained('facebook/dinov2-small').eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    with torch.no_grad():
        for d in DIRS:
            rgb = np.load(d / 'hold_patches96_clean.npz')['rgb']
            mask = (np.abs(rgb.astype(np.int16) - 115).max(-1) > 12).astype(np.float32)
            tight, tmask = tight_crop(rgb, mask)
            # save tight patches for inspection / reuse
            np.savez_compressed(d / 'hold_patches_tight96.npz', rgb=tight)
            N = len(tight)
            cls_l, mm_l = [], []
            for i in range(0, N, 32):
                x = torch.from_numpy(tight[i:i + 32].transpose(0, 3, 1, 2).astype(np.float32) / 255.).to(dev)
                x = F.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
                x = (x - mean) / std
                hs = m(pixel_values=x).last_hidden_state
                B = hs.shape[0]
                cls_l.append(hs[:, 0].cpu().numpy())
                tok = hs[:, 1:].view(B, 8, 8, -1)
                mk = torch.from_numpy(tmask[i:i + 32]).to(dev).unsqueeze(1)
                w = F.avg_pool2d(mk, kernel_size=12, stride=12).squeeze(1).reshape(B, 64)
                s = w.sum(1, keepdim=True)
                w = torch.where(s > 1e-4, w / s.clamp(min=1e-6), torch.full_like(w, 1.0 / 64))
                mm_l.append((tok.reshape(B, 64, -1) * w.unsqueeze(-1)).sum(1).cpu().numpy())
            np.save(d / 'vision_dino2_tight_cls.npy', np.concatenate(cls_l).astype(np.float32))
            np.save(d / 'vision_dino2_tight_maskmean.npy', np.concatenate(mm_l).astype(np.float32))
            print(d.relative_to(ROOT), N, 'saved tight cls/maskmean', flush=True)

if __name__ == '__main__':
    main()
