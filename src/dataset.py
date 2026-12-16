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
                 coord_mode='abs', angles=None, data_dir=None, role_mode='full'):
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
        s = c['samples']
        m = (s.split == split) & (s.label_valid == 1) & (s.ascensionist_count >= min_asc)
        if angles is not None:
            m = m & s.angle.isin(list(angles))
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
        self.climb_idx = self.df.climb_idx.to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        ci = self.climb_idx[i]
        a, b = self.off[ci], self.off[ci + 1]
        tf = self.tfeat[a:b].copy()
        tf[:, :5] /= 4.0  # metres -> ~unit scale; yrank stays 0..1
        ids = np.stack([self.pid[a:b], self.role[a:b], self.sid[a:b]], axis=1)
        cf = self.cfeat[ci].copy()
        cf[0] /= 30.0; cf[1] /= 20.0; cf[2] /= 20.0; cf[3:] /= 4.0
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
