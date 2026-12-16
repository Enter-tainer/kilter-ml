"""Torch dataset for Kilter climb samples (one row = climb x angle)."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'processed'
ANGLES = np.arange(0, 75, 5, dtype=np.int64)
ANGLE2IDX = {int(a): i for i, a in enumerate(ANGLES)}


class KilterDataset(Dataset):
    def __init__(self, split='train', min_asc=5, weighting='sqrtlog', ood_mode='all',
                 coord_mode='abs', angles=None, data_dir=None, role_mode='full', mirror_aug=0.0,
                 role_dropout=0.0, angles_exclude=None, asc_feat=False, geom_radius=False):
        # load once per data_dir, share across instances via class cache
        data_dir = Path(data_dir) if data_dir else OUT
        if not hasattr(KilterDataset, '_caches'):
            KilterDataset._caches = {}
        key = str(data_dir)
        if key not in KilterDataset._caches:
            tok = np.load(data_dir / 'tokens.npz')
            KilterDataset._caches[key] = dict(
                off=tok['offsets'],
                pid=tok['placement'].astype(np.int64),
                role=tok['role'].astype(np.int64),
                sid=tok['set_id'].astype(np.int64),
                tfeat=np.load(data_dir / 'token_feats.npy'),
                cfeat=np.load(data_dir / 'climb_feats.npy'),
                climbs=pd.read_parquet(data_dir / 'climbs.parquet'),
                samples=pd.read_parquet(data_dir / 'samples.parquet'),
            )
        c = KilterDataset._caches[key]
        self.coord_mode = coord_mode
        self.role_mode = role_mode
        self.mirror_aug = mirror_aug
        self.role_dropout = role_dropout
        self.asc_feat = asc_feat
        self.geom_radius = geom_radius
        if geom_radius:
            hp = data_dir / 'hold_size_feats.npy'
            if hp.exists():
                rad_in = np.load(hp)[:, 1] / 2.0
                rad_m = rad_in * 0.0254
                self.rad_tok = rad_m[c['pid']]
            else:
                self.rad_tok = np.zeros(len(c['pid']), dtype=np.float32)
            self._geom_cache = {}
        self.mirror_perm = None
        mp = data_dir / 'mirror_perm.npy'
        if mirror_aug > 0 and mp.exists():
            self.mirror_perm = torch.from_numpy(np.load(mp).astype(np.int64))
            import json as _json
            meta = _json.loads((data_dir / 'mirror_meta.json').read_text())
            self.mirror_cx = float(meta['cx_inch']) * 0.0254 / 4.0
        s = c['samples']
        m = (s.split == split) & (s.label_valid == 1) & (s.ascensionist_count >= min_asc)
        if angles is not None:
            m = m & s.angle.isin(list(angles))
        if angles_exclude is not None:
            m = m & ~s.angle.isin(list(angles_exclude))
        if ood_mode != 'all':
            ood_path = OUT / 'ood_flags.parquet'
            if not ood_path.exists():
                raise FileNotFoundError('run src/make_ood_split.py first')
            fl = pd.read_parquet(ood_path).set_index('climb_idx')['ood']
            ood_flag = s.climb_idx.map(fl).fillna(0).to_numpy() == 1
            m = m & ood_flag if ood_mode == 'only' else m & ~ood_flag
        self.df = s[m].reset_index(drop=True)
        self.off = c['off']; self.pid = c['pid']; self.role = c['role']; self.sid = c['sid']
        self.tfeat = c['tfeat']; self.cfeat = c['cfeat']
        # grade_bin: grade_id 10..33 -> 0..23
        self.grade = np.clip(self.df.grade_id.to_numpy(), 10, 33) - 10
        # V grade (from the string, robust to mapping)
        self.vgrade = self.df.v_grade.str.extract(r'V(\d+)')[0].astype(np.float32).fillna(0).to_numpy()
        self.y = self.df.difficulty_average.to_numpy(dtype=np.float32)
        asc = self.df.ascensionist_count.to_numpy(dtype=np.float32)
        if weighting == 'none':
            w = np.ones_like(asc)
        elif weighting == 'log':
            w = np.log1p(asc)
        else:
            w = np.sqrt(np.log1p(asc))
        self.w = (w / w.mean()).astype(np.float32)
        self.angle = self.df.angle.to_numpy(dtype=np.int64)
        self._asc_scaled = (np.log1p(self.df.ascensionist_count.to_numpy(dtype=np.float32)) / 5.0).astype(np.float32)
        self.climb_idx = self.df.climb_idx.to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        ci = self.climb_idx[i]
        a, b = self.off[ci], self.off[ci + 1]
        tf = self.tfeat[a:b].copy()
        if self.geom_radius:
            f3 = self._geom_cache.get(ci)
            if f3 is None:
                xy = self.tfeat[a:b, :2]
                rad = self.rad_tok[a:b]
                d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
                surf = np.maximum(d - rad[:, None] - rad[None, :], 0.01)
                np.fill_diagonal(surf, np.inf)
                rr = self.role[a:b]
                def mind(mask):
                    if not mask.any():
                        return np.zeros(len(surf), dtype=np.float32)
                    v = surf[:, mask].min(1)
                    return np.where(np.isfinite(v), v, 0.0).astype(np.float32)
                f3 = np.stack([mind(np.ones(len(surf), dtype=bool)), mind(rr == 1), mind(rr == 3)], 1)
                self._geom_cache[ci] = f3
            tf[:, 2:5] = f3
        tf[:, :5] /= 4.0  # metres -> ~unit scale; yrank stays 0..1
        ids = np.stack([self.pid[a:b], self.role[a:b], self.sid[a:b]], axis=1)
        cf = self.cfeat[ci].copy()
        cf[0] /= 30.0; cf[1] /= 20.0; cf[2] /= 20.0; cf[3:] /= 4.0
        if self.asc_feat:
            cf = np.concatenate([cf, [self._asc_scaled[i]]]).astype(np.float32)
        ang = int(self.angle[i])
        if self.coord_mode != 'abs':
            cx = tf[:, 0].mean(); cy = tf[:, 1].mean()
            xr = tf[:, 0] - cx; yr = tf[:, 1] - cy
            if self.coord_mode == 'rel':
                tf[:, 0] = xr; tf[:, 1] = yr
            elif self.coord_mode == 'world3d':
                th = np.deg2rad(ang)
                tf[:, 0] = xr
                tf[:, 1] = yr * np.cos(th)   # gravity-vertical component along wall
                tf[:, 5] = yr * np.sin(th)   # normal (out-of-wall) component; replaces y-rank
        if self.role_mode != 'full':
            roles = ids[:, 1].copy()
            if self.role_mode == 'no_roles':
                roles[:] = 1
            elif self.role_mode == 'no_foot_role':
                roles[roles == 3] = 1
            elif self.role_mode == 'no_startfinish':
                roles[(roles == 0) | (roles == 2)] = 1
            elif self.role_mode == 'heuristic':
                # ordinary wall: no foot-only holds; starts = 2 lowest holds, finish = highest hold
                ys = tf[:, 1]; order = np.argsort(ys)
                roles[:] = 1; roles[order[:2]] = 0; roles[order[-1]] = 2
            ids[:, 1] = roles
            xy = tf[:, :2]
            d2 = (xy[:, None, :] - xy[None, :, :]) ** 2
            d2 = d2.sum(-1); np.fill_diagonal(d2, np.inf)
            hm = roles == 1
            if hm.any():
                dh = np.sqrt(d2[:, hm].min(1)); tf[:, 3] = np.where(np.isfinite(dh), dh, 0)
            else:
                tf[:, 3] = 0
            fm = roles == 3
            if fm.any():
                df = np.sqrt(d2[:, fm].min(1)); tf[:, 4] = np.where(np.isfinite(df), df, 0)
            else:
                tf[:, 4] = 0
        if self.role_dropout > 0 and np.random.rand() < self.role_dropout:
            ids = ids.copy()
            roles = np.ones(len(ids), dtype=ids.dtype)
            order = np.argsort(tf[:, 1])
            roles[order[:2]] = 0; roles[order[-1]] = 2
            ids[:, 1] = roles
            xy = tf[:, :2]
            d2 = (xy[:, None, :] - xy[None, :, :]) ** 2
            d2 = d2.sum(-1); np.fill_diagonal(d2, np.inf)
            hm = roles == 1
            if hm.any():
                dh = np.sqrt(d2[:, hm].min(1)); tf[:, 3] = np.where(np.isfinite(dh), dh, 0)
            else:
                tf[:, 3] = 0
            tf[:, 4] = 0
        if self.mirror_perm is not None and np.random.rand() < self.mirror_aug:
            tf[:, 0] = self.mirror_cx - tf[:, 0]
            ids = ids.copy()
            ids[:, 0] = self.mirror_perm.numpy()[ids[:, 0]]
        return (torch.from_numpy(tf), torch.from_numpy(ids), torch.from_numpy(cf),
                torch.tensor(ANGLE2IDX.get(ang, 0), dtype=torch.long),
                torch.tensor(ang / 90.0, dtype=torch.float32),
                torch.tensor(self.y[i], dtype=torch.float32),
                torch.tensor(self.grade[i], dtype=torch.long),
                torch.tensor(self.w[i], dtype=torch.float32),
                torch.tensor(self.vgrade[i], dtype=torch.float32),
                torch.tensor(ang, dtype=torch.long),
                torch.tensor(int(ci), dtype=torch.long))

    @staticmethod
    def collate(batch):
        tfs, ids, cfs, aidx, ascal, ys, gs, ws, vs, angs, cis = zip(*batch)
        lens = torch.tensor([len(t) for t in tfs])
        L = int(lens.max())
        B = len(batch)
        tf = torch.zeros(B, L, 6)
        idt = torch.zeros(B, L, 3, dtype=torch.long)
        for k, (a, b) in enumerate(zip(tfs, ids)):
            tf[k, :len(a)] = a; idt[k, :len(b)] = b
        mask = torch.arange(L)[None, :] >= lens[:, None]  # True = padding
        return dict(
            tf=tf, ids=idt, cfeat=torch.stack(cfs),
            aidx=torch.stack(aidx), ascal=torch.stack(ascal),
            y=torch.stack(ys), grade=torch.stack(gs), w=torch.stack(ws), v=torch.stack(vs),
            angle=torch.stack(angs), climb_idx=torch.stack(cis), mask=mask, lens=lens,
        )


class FastKilterDataset(KilterDataset):
    """CSR token cache: flat tokens grouped by sample + vectorised collate (no per-sample Python work).
    Supports coord_mode='abs', role_mode='full'. __getitem__ returns the sample index; use FastKilterDataset.collate."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        assert self.coord_mode == 'abs' and self.role_mode == 'full', 'FastKilterDataset supports abs/full only'
        N = len(self.df)
        ci_arr = self.climb_idx.astype(np.int64)
        # per-climb scaled tensors
        tf_c = {}; id_c = {}
        for ci in np.unique(ci_arr):
            ci = int(ci); a, b = int(self.off[ci]), int(self.off[ci + 1])
            tf = self.tfeat[a:b].copy(); tf[:, :5] /= 4.0
            tf_c[ci] = torch.from_numpy(tf)
            id_c[ci] = torch.from_numpy(
                np.stack([self.pid[a:b], self.role[a:b], self.sid[a:b]], axis=1).astype(np.int64))
        # concat tokens in sample order (rows are grouped by climb_idx order in df? no: df arbitrary order)
        order = np.argsort(ci_arr, kind='stable')
        # build csr following original sample order i=0..N-1
        offs = np.zeros(N + 1, dtype=np.int64)
        for i in range(N):
            offs[i + 1] = offs[i] + (int(self.off[ci_arr[i] + 1]) - int(self.off[ci_arr[i]]))
        flat_tf = torch.empty(int(offs[-1]), 6, dtype=torch.float32)
        flat_ids = torch.empty(int(offs[-1]), 3, dtype=torch.int64)
        for i in range(N):
            ci = int(ci_arr[i]); a, b = int(offs[i]), int(offs[i + 1])
            flat_tf[a:b] = tf_c[ci]; flat_ids[a:b] = id_c[ci]
        self._s_off = torch.from_numpy(offs)
        self._flat_tf = flat_tf; self._flat_ids = flat_ids
        cf = self.cfeat[self.climb_idx].copy() if self.asc_feat else self.cfeat.copy()
        cf[:, 0] /= 30.0; cf[:, 1] /= 20.0; cf[:, 2] /= 20.0; cf[:, 3:] /= 4.0
        if self.asc_feat:
            cf = np.concatenate([cf, self._asc_scaled[:, None]], axis=1).astype(np.float32)
        self._cf = torch.from_numpy(cf.astype(np.float32))
        self._aidx = torch.tensor([ANGLE2IDX.get(int(a), 0) for a in self.angle], dtype=torch.long)
        self._ascal = torch.tensor(self.angle / 90.0, dtype=torch.float32)
        self._y = torch.from_numpy(self.y.astype(np.float32))
        self._grade = torch.from_numpy(self.grade.astype(np.int64))
        self._w = torch.from_numpy(self.w.astype(np.float32))
        self._v = torch.from_numpy(self.vgrade.astype(np.float32))
        self._ang = torch.from_numpy(self.angle.astype(np.int64))
        self._ci = torch.from_numpy(ci_arr)

    def __getitem__(self, i):
        return i

    def collate(self, batch):
        ds = self
        idx = torch.as_tensor(batch, dtype=torch.long)
        lens = ds._s_off[idx + 1] - ds._s_off[idx]
        B = idx.shape[0]; L = int(lens.max()); tot = int(lens.sum())
        cum = torch.cumsum(lens, 0)
        in_off = torch.arange(tot) - torch.repeat_interleave(cum - lens, lens)
        tok_idx = torch.repeat_interleave(ds._s_off[idx], lens) + in_off
        base = torch.repeat_interleave(torch.arange(B), lens) * L + in_off
        tf = torch.zeros(B * L, 6, dtype=torch.float32)
        tf[base] = ds._flat_tf.index_select(0, tok_idx)
        ids = torch.zeros(B * L, 3, dtype=torch.long)
        ids[base] = ds._flat_ids.index_select(0, tok_idx)
        mask = torch.arange(L)[None, :] >= lens[:, None]
        return dict(tf=tf.view(B, L, 6), ids=ids.view(B, L, 3), cfeat=ds._cf.index_select(0, idx),
                    aidx=ds._aidx.index_select(0, idx), ascal=ds._ascal.index_select(0, idx),
                    y=ds._y.index_select(0, idx), grade=ds._grade.index_select(0, idx),
                    w=ds._w.index_select(0, idx), v=ds._v.index_select(0, idx),
                    angle=ds._ang.index_select(0, idx), climb_idx=ds._ci.index_select(0, idx), mask=mask)

    @staticmethod
    def make_loader(ds, **kw):
        from torch.utils.data import DataLoader
        return DataLoader(ds, collate_fn=ds.collate, **kw)
