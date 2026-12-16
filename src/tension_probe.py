"""Probe explicit body-tension / layout geometry features on Kilter val/test residuals of release v1."""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from dataset import KilterDataset
from models import SetEncoder
from mix_train import BoardDataset
from scipy.spatial import ConvexHull
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'data/processed_v2'
BODY_H = 1.75
SHOULDER = 0.45
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- load release checkpoint (all 8 boards in vis_table/hold_table) ---
ck = torch.load(ROOT / 'release/kilter-ml-vision-v1.pt', map_location='cpu')
sd = ck['enc']
vis_table = sd['vis_table']; hold_table = sd['hold_table']
model = SetEncoder(dim=128, layers=4, heads=4, dropout=0.1, ff_mult=4, use_ids=False, pool='cls_mean',
                   swiglu=True, emb_norm=True, attnres=True, use_mask_flag=True, cfeat_dim=6,
                   n_placements=4287, n_sets=2, vision_table=vis_table, vis_proj_dim=32,
                   hold_table=hold_table, hold_film=True).to(dev).eval()
model.load_state_dict(sd, strict=True)


@torch.no_grad()
def predict(split):
    ds = KilterDataset(split, 5, 'sqrtlog', data_dir=str(DIR))
    w = BoardDataset(ds, 0, 0)
    dl = DataLoader(w, batch_size=512, collate_fn=KilterDataset.collate)
    P, Y = [], []
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        p, _, _ = model(b['tf'], b['ids'], b['cfeat'], b['aidx'], b['ascal'], b['mask'])
        P.append(p.cpu().numpy()); Y.append(b['y'].cpu().numpy())
    return np.concatenate(P), np.concatenate(Y)


# --- tension features from tokens ---
tok = np.load(DIR / 'tokens.npz')
off = tok['offsets']; tpl = tok['placement']; trole = tok['role']
tx = tok['x_in'].astype(np.float32) * 0.0254
ty = tok['y_in'].astype(np.float32) * 0.0254


def dists(a, b=None):
    if len(a) == 0:
        return np.array([0.0])
    if b is None:
        if len(a) < 2:
            return np.array([0.0])
        d = np.sqrt(((a[:, None, :] - a[None, :, :]) ** 2).sum(-1))
        return d[np.triu_indices(len(a), 1)]
    if len(b) == 0:
        return np.array([0.0])
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return d.ravel()


def climb_features(ci):
    s, e = off[ci], off[ci + 1]
    xy = np.stack([tx[s:e], ty[s:e]], 1)
    roles = trole[s:e]
    hands = xy[roles >= 1] if (roles >= 1).any() else xy
    feet = xy[roles == 0] if (roles == 0).any() else np.zeros((0, 2))
    starts = xy[roles == 3]; finishes = xy[roles == 2]
    n = len(xy)
    w = float(xy[:, 0].max() - xy[:, 0].min()) if n else 0.0
    h = float(xy[:, 1].max() - xy[:, 1].min()) if n else 0.0
    hull_area = 0.0; hull_per = 0.0
    if n >= 3:
        try:
            hh = ConvexHull(xy); hull_area = float(hh.volume); hull_per = float(hh.area)
        except Exception:
            pass
    hh_d = dists(hands); ff_d = dists(feet); hf_d = dists(hands, feet); all_d = dists(xy)
    hc = hands.mean(0) if len(hands) else xy.mean(0)
    fc = feet.mean(0) if len(feet) else hc
    return np.array([
        n, len(hands), len(feet),
        w / BODY_H, h / BODY_H, hull_area / BODY_H ** 2, hull_per / BODY_H,
        hh_d.mean() / BODY_H, hh_d.max() / BODY_H,
        ff_d.mean() / BODY_H, ff_d.max() / BODY_H,
        hf_d.min() / BODY_H, hf_d.mean() / BODY_H, hf_d.max() / BODY_H,
        all_d.mean() / BODY_H, all_d.min() / BODY_H,
        (abs(hc[0] - fc[0])) / BODY_H, (hc[1] - fc[1]) / BODY_H,
        abs(hc[0] - fc[0]) / max(float(ff_d.max()), 0.15),
        hh_d.max() / SHOULDER if len(hh_d) else 0.0,
        (np.sqrt(((starts.mean(0) - finishes.mean(0)) ** 2).sum()) / BODY_H) if len(starts) and len(finishes) else 0.0,
        n / max(hull_area, 0.05),
    ], dtype=np.float32)


FEAT_NAMES = ['n_holds', 'n_hands', 'n_feet', 'width', 'height', 'hull_area', 'hull_per',
              'hh_mean', 'hh_max', 'ff_mean', 'ff_max', 'hf_min', 'hf_mean', 'hf_max',
              'all_mean', 'all_min', 'hc_fc_dx', 'hc_fc_dy', 'barn_door', 'hand_span_shoulder',
              'start_finish', 'hold_density']

samples = pd.read_parquet(DIR / 'samples.parquet')
res = {}
feats_cache = {}
for split in ['val', 'test']:
    p, y = predict(split)
    idx = samples.index[samples.split == split]
    # KilterDataset preserves sample order within split (samples ordered by split? use its own index)
    sp = samples[(samples.split == split) & (samples.label_valid == 1) & (samples.ascensionist_count >= 5)].reset_index(drop=True)
    assert len(sp) == len(y), (len(sp), len(y))
    X = np.stack([climb_features(int(ci)) for ci in sp.climb_idx])
    feats_cache[split] = (p, y, X)
    print(split, len(y), 'baseline MAE', round(float(np.abs(p - y).mean()), 4))

pv, yv, Xv = feats_cache['val']; pt, yt, Xt = feats_cache['test']
mu, sdv = Xv.mean(0), Xv.std(0) + 1e-6
Xvz, Xtz = (Xv - mu) / sdv, (Xt - mu) / sdv
base_val = float(np.abs(pv - yv).mean()); base_test = float(np.abs(pt - yt).mean())
corr = {}
for i, nm in enumerate(FEAT_NAMES):
    c = np.corrcoef(Xvz[:, i], (yv - pv))[0, 1]
    corr[nm] = round(float(c), 3) if np.isfinite(c) else 0.0
# residual models: predict y from [pred, tension features], fit on val, eval test
for name, clf in [
    ('hgb', HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_depth=3, l2_regularization=1.0, random_state=0)),
    ('ridge', Ridge(alpha=10.0)),
]:
    Fv = np.concatenate([pv[:, None], Xvz], 1)
    Ft = np.concatenate([pt[:, None], Xtz], 1)
    clf.fit(Fv, yv)
    pred_t = clf.predict(Ft)
    res[name] = dict(val_mae=round(float(np.abs(clf.predict(Fv) - yv).mean()), 4),
                     test_mae=round(float(np.abs(pred_t - yt).mean()), 4),
                     test_gain=round(base_test - float(np.abs(pred_t - yt).mean()), 4))
res.update(baseline_val=round(base_val, 4), baseline_test=round(base_test, 4),
           residual_corr_val={k: v for k, v in sorted(corr.items(), key=lambda kv: -abs(kv[1]))})
print(json.dumps(res, indent=2))
(ROOT / 'results/tension_probe.json').write_text(json.dumps(res, indent=2))
