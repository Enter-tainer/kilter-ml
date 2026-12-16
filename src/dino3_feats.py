"""DINOv3 ViT-S/16 features from the non-gated timm safetensors mirror (timm/vit_small_patch16_dinov3.lvd1689m).

Maps timm keys into transformers DINOv3ViTModel (strict load) and saves per-board:
  vision_dino3_cls.npy (384), vision_dino3_patchmean.npy (384), vision_dino3_maskmean.npy (384)
"""
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from safetensors import safe_open
from transformers import DINOv3ViTConfig, DINOv3ViTModel
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / 'data/processed_v2', ROOT / 'data/cross/tension/processed',
        ROOT / 'data/cross/tension10/processed', ROOT / 'data/cross/tension11/processed',
        ROOT / 'data/cross/decoy/processed', ROOT / 'data/cross/grasshopper/processed',
        ROOT / 'data/cross/soill/processed', ROOT / 'data/cross/touchstone/processed']


def load_dino3():
    p = hf_hub_download('timm/vit_small_patch16_dinov3.lvd1689m', 'model.safetensors')
    f = safe_open(p, 'pt')
    T = lambda k: f.get_tensor(k)
    sd = {}
    sd['embeddings.cls_token'] = T('cls_token')
    sd['embeddings.mask_token'] = torch.zeros_like(T('cls_token'))
    sd['embeddings.register_tokens'] = T('reg_token')
    sd['embeddings.patch_embeddings.weight'] = T('patch_embed.proj.weight')
    sd['embeddings.patch_embeddings.bias'] = T('patch_embed.proj.bias')
    for i in range(12):
        pre, hp = f'blocks.{i}.', f'layer.{i}.'
        for nm in ['norm1.weight', 'norm1.bias', 'norm2.weight', 'norm2.bias']:
            sd[hp + nm] = T(pre + nm)
        q, k, v = T(pre + 'attn.qkv.weight').chunk(3, 0)
        sd[hp + 'attention.q_proj.weight'] = q
        sd[hp + 'attention.k_proj.weight'] = k
        sd[hp + 'attention.v_proj.weight'] = v
        sd[hp + 'attention.o_proj.weight'] = T(pre + 'attn.proj.weight')
        sd[hp + 'attention.o_proj.bias'] = T(pre + 'attn.proj.bias')
        sd[hp + 'layer_scale1.lambda1'] = T(pre + 'gamma_1')
        sd[hp + 'layer_scale2.lambda1'] = T(pre + 'gamma_2')
        sd[hp + 'mlp.up_proj.weight'] = T(pre + 'mlp.fc1.weight')
        sd[hp + 'mlp.up_proj.bias'] = T(pre + 'mlp.fc1.bias')
        sd[hp + 'mlp.down_proj.weight'] = T(pre + 'mlp.fc2.weight')
        sd[hp + 'mlp.down_proj.bias'] = T(pre + 'mlp.fc2.bias')
    sd['norm.weight'] = T('norm.weight')
    sd['norm.bias'] = T('norm.bias')
    cfg = DINOv3ViTConfig(image_size=112, patch_size=16, hidden_size=384, intermediate_size=1536,
                          num_hidden_layers=12, num_attention_heads=6, hidden_act='gelu',
                          num_register_tokens=4, query_bias=False, key_bias=False, value_bias=False,
                          proj_bias=True, mlp_bias=True)
    m = DINOv3ViTModel(cfg)
    res = m.load_state_dict(sd, strict=False)
    assert not res.missing_keys and not res.unexpected_keys, (res.missing_keys, res.unexpected_keys)
    return m.eval()


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m = load_dino3().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    with torch.no_grad():
        for d in DIRS:
            z = np.load(d / 'hold_patches96_clean.npz')['rgb']
            mask = (np.abs(z.astype(np.int16) - 115).max(-1) > 12).astype(np.float32)
            N = len(z)
            out_cls, out_pm, out_mm = [], [], []
            for i in range(0, N, 32):
                rgb = z[i:i + 32]
                x = torch.from_numpy(rgb.transpose(0, 3, 1, 2).astype(np.float32) / 255.).to(dev)
                x = F.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
                x = (x - mean) / std
                hs = m(pixel_values=x).last_hidden_state
                B = hs.shape[0]
                cls = hs[:, 0]
                tok = hs[:, 5:]           # after CLS + 4 register tokens -> 7x7 = 49 patch tokens
                pm = tok.mean(1)
                mk = torch.from_numpy(mask[i:i + 32]).to(dev).unsqueeze(1)
                w = F.adaptive_avg_pool2d(mk, (7, 7)).squeeze(1).reshape(B, 49)
                s = w.sum(1, keepdim=True)
                w = torch.where(s > 1e-4, w / s.clamp(min=1e-6), torch.full_like(w, 1.0 / 49))
                mm = (tok * w.unsqueeze(-1)).sum(1)
                out_cls.append(cls.cpu().numpy()); out_pm.append(pm.cpu().numpy()); out_mm.append(mm.cpu().numpy())
            np.save(d / 'vision_dino3_cls.npy', np.concatenate(out_cls).astype(np.float32))
            np.save(d / 'vision_dino3_patchmean.npy', np.concatenate(out_pm).astype(np.float32))
            np.save(d / 'vision_dino3_maskmean.npy', np.concatenate(out_mm).astype(np.float32))
            print(d.relative_to(ROOT), N, 'saved dino3 cls/patchmean/maskmean', flush=True)

if __name__ == '__main__':
    main()
