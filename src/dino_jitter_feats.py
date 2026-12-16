"""Color-jittered multi-view DINOv2 features: average CLS/maskmean over original + 3 color/brightness-jittered
views (jitter only foreground pixels; background stays gray 115). Reduces palette/brightness shortcuts while
keeping shape/shading.]
"""
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from transformers import Dinov2Model

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / 'data/processed_v2', ROOT / 'data/cross/tension/processed',
        ROOT / 'data/cross/tension10/processed', ROOT / 'data/cross/tension11/processed',
        ROOT / 'data/cross/decoy/processed', ROOT / 'data/cross/grasshopper/processed',
        ROOT / 'data/cross/soill/processed', ROOT / 'data/cross/touchstone/processed']


def make_views(rgb, mask):
    """rgb uint8 [N,96,96,3], mask bool [N,96,96] -> list of 4 float arrays [N,96,96,3] in 0..1."""
    x = rgb.astype(np.float32) / 255.0
    m = mask[..., None].astype(np.float32)
    bg = np.full_like(x, 115.0 / 255.0)
    rng = np.random.default_rng(0)
    views = []
    # view 0: original
    views.append(x)
    # view 1: desaturate 50%
    gray = (0.299 * x[..., 0:1] + 0.587 * x[..., 1:2] + 0.114 * x[..., 2:3])
    v = 0.5 * x + 0.5 * gray; views.append(bg * (1 - m) + v * m)
    # view 2: random per-channel gains (per image)
    gains = rng.uniform(0.65, 1.35, size=(len(x), 1, 1, 3)).astype(np.float32)
    v = np.clip(x * gains, 0, 1); views.append(bg * (1 - m) + v * m)
    # view 3: brightness/contrast jitter + channel mix
    b = rng.uniform(0.75, 1.25, size=(len(x), 1, 1, 1)).astype(np.float32)
    c = rng.uniform(0.85, 1.15, size=(len(x), 1, 1, 1)).astype(np.float32)
    v = np.clip((x - 0.5) * c + 0.5, 0, 1) * b
    v = np.clip(v, 0, 1); views.append(bg * (1 - m) + v * m)
    return views


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Dinov2Model.from_pretrained('facebook/dinov2-small').eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    with torch.no_grad():
        for d in DIRS:
            z = np.load(d / 'hold_patches96_clean.npz')['rgb']
            mask = (np.abs(z.astype(np.int16) - 115).max(-1) > 12)
            views = make_views(z, mask)
            N = len(z)
            cls_s = np.zeros((N, 384), dtype=np.float32); mm_s = np.zeros((N, 384), dtype=np.float32)
            n_views = len(views)
            for v in views:
                cl, mm = [], []
                for i in range(0, N, 32):
                    x = torch.from_numpy(v[i:i+32].transpose(0, 3, 1, 2).astype(np.float32)).to(dev)
                    x = F.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
                    x = (x - mean) / std
                    hs = model(pixel_values=x).last_hidden_state
                    B = hs.shape[0]
                    cl.append(hs[:, 0].cpu().numpy())
                    tok = hs[:, 1:].view(B, 8, 8, -1)
                    mk = torch.from_numpy(mask[i:i+32].astype(np.float32)).to(dev).unsqueeze(1)
                    w = F.avg_pool2d(mk, kernel_size=12, stride=12).squeeze(1).reshape(B, 64)
                    s = w.sum(1, keepdim=True)
                    w = torch.where(s > 1e-4, w / s.clamp(min=1e-6), torch.full_like(w, 1.0 / 64))
                    mm.append((tok.reshape(B, 64, -1) * w.unsqueeze(-1)).sum(1).cpu().numpy())
                cls_s += np.concatenate(cl) / n_views
                mm_s += np.concatenate(mm) / n_views
            np.save(d / 'vision_dino_jitter_cls.npy', cls_s.astype(np.float32))
            np.save(d / 'vision_dino_jitter_maskmean.npy', mm_s.astype(np.float32))
            print(d.relative_to(ROOT), N, 'saved jitter-avg cls/maskmean', flush=True)

if __name__ == '__main__':
    main()
