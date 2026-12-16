"""Zero-shot cross-board eval: Kilter-trained model on Tension.

Modes for the hold-id embedding (Kilter has 692 placement ids, Tension has 303 different holds):
- zero : zero out all pid embeddings (treat every hold id as unknown)
- mean : replace every pid embedding by the mean Kilter pid embedding (a learned 'unknown hold' vector)
- norm : keep only tensors; no change (meaningless, reference)
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from dataset import KilterDataset
from models import SetEncoder
from train import GRADE_TO_V

ROOT = Path(__file__).resolve().parents[1]


def metrics(pred, y):
    pid = np.clip(np.rint(pred), 10, 33).astype(int)
    tid = np.clip(np.rint(y), 10, 33).astype(int)
    pv = GRADE_TO_V[pid]; tv = GRADE_TO_V[tid]
    return dict(mae=float(np.abs(pred - y).mean()),
                exact_v=float(np.mean(pv == tv)), within1_v=float(np.mean(np.abs(pv - tv) <= 1)),
                within1_id=float(np.mean(np.abs(pid - tid) <= 1)))


@torch.no_grad()
def run(model, loader, device):
    model.eval(); ps, ys = [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        p, _, _ = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
        ps.append(p.cpu().numpy()); ys.append(b['y'].cpu().numpy())
    return np.concatenate(ps), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, default=str(ROOT / 'ckpt/final_s0.pt'))
    ap.add_argument('--data-dir', type=str, default=str(ROOT / 'data/cross/tension/processed'))
    ap.add_argument('--split', type=str, default='test')
    ap.add_argument('--batch', type=int, default=512)
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ds = KilterDataset(args.split, 5, 'sqrtlog', data_dir=args.data_dir)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=False,
                                     collate_fn=KilterDataset.collate)
    print(f'{args.data_dir} {args.split}: n={len(ds)}')

    model = SetEncoder(dim=128, layers=4, heads=4, swiglu=True, attnres=True, emb_norm=True,
                       use_mask_flag=True).to(device)
    sd = torch.load(args.ckpt, map_location='cpu')
    if isinstance(sd, dict) and 'enc' in sd:
        sd = sd['enc']
    cur = model.state_dict()
    sd = {k: v for k, v in sd.items() if k in cur and cur[k].shape == v.shape}
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f'loaded ckpt {args.ckpt}: matched={len(sd)} missing={len(miss)} unexpected={len(unexp)}')

    orig = model.pid_emb.weight.detach().clone()
    for mode in ['mean', 'zero']:
        with torch.no_grad():
            if mode == 'mean':
                model.pid_emb.weight.copy_(orig.mean(0, keepdim=True).expand_as(orig))
            else:
                model.pid_emb.weight.zero_()
        p, y = run(model, dl, device)
        m = metrics(p, y)
        print(f'zero-shot [{mode:4s}] MAE {m["mae"]:.4f}  ±1id {m["within1_id"]:.4f}  exactV {m["exact_v"]:.4f}  ±1V {m["within1_v"]:.4f}')
        # per-angle
        ang = ds.angle
        for a in [20, 30, 40, 45]:
            sel = ang == a
            if sel.sum():
                print(f'    angle {a}: n={int(sel.sum())} MAE {np.abs(p[sel]-y[sel]).mean():.3f}')
        with torch.no_grad():
            model.pid_emb.weight.copy_(orig)


if __name__ == '__main__':
    main()
