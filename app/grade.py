#!/usr/bin/env python3
"""Grade a Kilter Board climb from its frames string.

Standalone inference CLI around the fine-tuned SetEncoder checkpoint
(ckpt/final_s0.pt).  Everything needed at inference time is derived from
data/processed/placements.csv (placement geometry / set ids),
data/processed/difficulty_grades.csv (difficulty id -> Font / V grade) and
src/models.py (the model definition).  --climb-uuid additionally reads
data/processed/climbs.parquet + tokens.npz.

Usage:
    python app/grade.py \
        --frames 'p1192r42p1200r43' --angle 40
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / 'data' / 'processed'
SRC = ROOT / 'src'
DEFAULT_CKPT = ROOT / 'ckpt' / 'final_s0.pt'
DEFAULT_PLACEMENTS = PROCESSED / 'placements.csv'
DEFAULT_GRADES = PROCESSED / 'difficulty_grades.csv'
CLIMBS_PARQUET = PROCESSED / 'climbs.parquet'
TOKENS_NPZ = PROCESSED / 'tokens.npz'

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Must match the checkpoint architecture (state_dict keys/shapes are checked on load).
MODEL_CFG = dict(
    dim=128, layers=4, heads=4, dropout=0.1, ff_mult=4, placement_dropout=0.0,
    use_ids=True, pool='cls_mean', qk_norm=False, swiglu=True, emb_norm=True,
    layerscale=False, attnres=True, shortconv=False, angle_film=False,
    use_mask_flag=True, nll=False,
)
N_PLACEMENTS = 692
N_BINS = 24  # difficulty ids 10..33

# Frames string format: repeated 'p<placement_id>r<role_id>'.
FRAME_RE = re.compile(r'p(\d+)r(\d+)')
# Role id families, same table as src/build_dataset.py.
ROLE_FAMILY = {
    12: 0, 20: 0, 24: 0, 28: 0, 32: 0, 42: 0,  # start
    13: 1, 21: 1, 25: 1, 29: 1, 33: 1, 43: 1,  # hand / middle
    14: 2, 22: 2, 26: 2, 30: 2, 34: 2, 44: 2,  # finish
    15: 3, 23: 3, 27: 3, 31: 3, 35: 3, 45: 3,  # foot
}
ROLE_NAMES = ['start', 'hand', 'finish', 'foot']
ROLE_IDS = [12, 13, 14, 15]  # canonical role id per family (used to rebuild frames strings)
ANGLES = np.arange(0, 75, 5, dtype=np.int64)
VALID_ANGLES = [int(a) for a in ANGLES]
ANGLE2IDX = {int(a): i for i, a in enumerate(ANGLES)}
INCH_TO_M = 0.0254
V_RE = re.compile(r'V(\d+)')


def validate_angle(angle: int) -> int:
    angle = int(angle)
    if angle not in ANGLE2IDX:
        raise ValueError(f'angle must be one of {VALID_ANGLES} (got {angle})')
    return angle


class PlacementTable:
    """placement_id -> sorted embedding index, geometry (metres) and set index."""

    def __init__(self, path: Path | str = DEFAULT_PLACEMENTS):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f'placements csv not found: {path}')
        with open(path, newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f'placements csv is empty: {path}')
        # build_dataset.py builds the embedding table from sorted(placements), so the
        # row order here must be sorted placement_id regardless of the csv's order.
        rows.sort(key=lambda r: int(r['placement_id']))
        pids = np.array([int(r['placement_id']) for r in rows], dtype=np.int64)
        if len(np.unique(pids)) != len(pids):
            raise ValueError(f'duplicate placement_id values in {path}')
        self.placement_ids = pids
        self.pid2idx = {int(p): i for i, p in enumerate(pids)}
        set_ids = sorted({int(r['set_id']) for r in rows})
        self.set_ids = set_ids
        self.set2idx = {s: i for i, s in enumerate(set_ids)}
        self.set_idx = np.array([self.set2idx[int(r['set_id'])] for r in rows], dtype=np.int64)
        # featurize.py converts inch coordinates to metres in float32.
        self.x_m = np.array([float(r['x']) for r in rows], dtype=np.float32) * INCH_TO_M
        self.y_m = np.array([float(r['y']) for r in rows], dtype=np.float32) * INCH_TO_M


class DifficultyTable:
    """difficulty id <-> boulder_name <-> V grade (same mapping as src/train.py)."""

    def __init__(self, path: Path | str = DEFAULT_GRADES):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f'difficulty grades csv not found: {path}')
        with open(path, newline='') as f:
            rows = list(csv.DictReader(f))
        self.by_id = {}
        self.grade_to_v = np.zeros(40, dtype=np.int64)
        for r in rows:
            did = int(r['difficulty'])
            boulder = str(r.get('boulder_name') or '')
            v_raw = str(r.get('v_grade') or '')
            m = V_RE.search(v_raw)
            v = int(m.group(1)) if m else 0
            if 0 <= did < 40:
                self.grade_to_v[did] = v
            self.by_id[did] = dict(difficulty=did, boulder_name=boulder, v_grade=v_raw, v=v)

    def v_of_grade_id(self, grade_id: int) -> int:
        did = int(min(max(int(grade_id), 0), 39))
        return int(self.grade_to_v[did])

    def info(self, grade_id: int) -> dict:
        return self.by_id.get(int(grade_id), dict(difficulty=int(grade_id), boulder_name='',
                                                  v_grade=f'V{self.v_of_grade_id(grade_id)}',
                                                  v=self.v_of_grade_id(grade_id)))


def _import_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError(
            'PyTorch is required. Run with: '
            'python app/grade.py ...'
        ) from exc
    return torch


def parse_frames(frames: str, placements: PlacementTable):
    """Parse a frames string into tokens [(placement_idx, role, set_idx), ...]."""
    if not isinstance(frames, str):
        raise ValueError('frames must be a string')
    toks = []
    unknown_pids = []
    bad_roles = []
    for m in FRAME_RE.finditer(frames):
        pid = int(m.group(1))
        role_id = int(m.group(2))
        pidx = placements.pid2idx.get(pid)
        if pidx is None:
            unknown_pids.append(pid)
            continue
        fam = ROLE_FAMILY.get(role_id)
        if fam is None:
            bad_roles.append(role_id)
            continue
        toks.append((pidx, fam, int(placements.set_idx[pidx])))
    if unknown_pids:
        uniq = sorted(set(unknown_pids))
        raise ValueError(f'unknown placement id(s) in frames: {uniq[:10]}'
                         + (' ...' if len(uniq) > 10 else ''))
    if bad_roles:
        uniq = sorted(set(bad_roles))
        raise ValueError(f'unknown role id(s) in frames: {uniq[:10]} (valid: '
                         f'{sorted(ROLE_FAMILY)})')
    if not toks:
        raise ValueError(f'no p<id>r<role> tokens found in frames: {frames!r}')
    return toks


def featurize(pidx, role, sid, x_m, y_m):
    """Replicate src/featurize.py + src/dataset.py normalization for one climb.

    Returns (tf [n,6] float32 normalized, ids [n,3] int64, cf [6] float32
    normalized, cf_raw [6] float32 raw units).
    """
    pidx = np.asarray(pidx, dtype=np.int64)
    role = np.asarray(role, dtype=np.int64)
    sid = np.asarray(sid, dtype=np.int64)
    x = np.asarray(x_m, dtype=np.float32)
    y = np.asarray(y_m, dtype=np.float32)
    n = len(x)
    if n == 0:
        raise ValueError('cannot featurize an empty token list')

    tf = np.zeros((n, 6), dtype=np.float32)
    d2 = (x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2
    np.fill_diagonal(d2, np.inf)
    dall = np.sqrt(d2.min(1))
    dall = np.where(np.isfinite(dall), dall, 0.0)
    hand = role == 1
    if hand.any():
        dh = np.sqrt(d2[:, hand].min(1))
        dh = np.where(np.isfinite(dh), dh, 0.0)
    else:
        dh = np.zeros(n, dtype=np.float32)
    foot = role == 3
    if foot.any():
        df = np.sqrt(d2[:, foot].min(1))
        df = np.where(np.isfinite(df), df, 0.0)
    else:
        df = np.zeros(n, dtype=np.float32)
    order = np.argsort(np.argsort(y))
    yrank = order / max(n - 1, 1)
    tf[:, 0] = x
    tf[:, 1] = y
    tf[:, 2] = dall
    tf[:, 3] = dh
    tf[:, 4] = df
    tf[:, 5] = yrank
    cf_raw = np.array([n, int(hand.sum()), int(foot.sum()),
                       x.max() - x.min(), y.max() - y.min(), y.mean()], dtype=np.float32)

    # Dataset normalization (src/dataset.py __getitem__).
    tf[:, :5] /= 4.0
    cf = cf_raw.copy()
    cf[0] /= 30.0
    cf[1] /= 20.0
    cf[2] /= 20.0
    cf[3:] /= 4.0
    ids = np.stack([pidx, role, sid], axis=1).astype(np.int64)
    return tf, ids, cf, cf_raw


class Grader:
    def __init__(self, ckpt: Path | str = DEFAULT_CKPT,
                 placements_path: Path | str = DEFAULT_PLACEMENTS,
                 grades_path: Path | str = DEFAULT_GRADES):
        self.torch = _import_torch()
        from models import SetEncoder  # src/models.py (path inserted at module import)

        self.placements = PlacementTable(placements_path)
        self.grades = DifficultyTable(grades_path)
        n_place = len(self.placements.placement_ids)
        if n_place != N_PLACEMENTS:
            raise RuntimeError(f'placements csv has {n_place} placements but the model expects '
                               f'{N_PLACEMENTS}')
        if len(self.placements.set_ids) > 2:
            raise RuntimeError(f'placements csv has {len(self.placements.set_ids)} set ids but '
                               f'the model supports at most 2')

        self.model = SetEncoder(**MODEL_CFG)
        ckpt = Path(ckpt)
        if not ckpt.exists():
            raise FileNotFoundError(f'checkpoint not found: {ckpt}')
        state = self.torch.load(ckpt, map_location='cpu')
        if isinstance(state, dict) and 'state_dict' in state and not any(
                str(k).startswith('blocks.') for k in state):
            state = state['state_dict']
        if not isinstance(state, dict):
            raise RuntimeError(f'checkpoint {ckpt} is not a state_dict (got {type(state)})')
        try:
            self.model.load_state_dict(state)
        except RuntimeError as exc:
            raise RuntimeError(
                f'checkpoint {ckpt} does not match SetEncoder config {MODEL_CFG}: {exc}'
            ) from exc
        self.model.eval()

    # ------------------------------------------------------------------ inference
    def _predict(self, tf, ids, cf, angles):
        """One batched forward pass for a single climb evaluated at several angles."""
        torch = self.torch
        angles = [validate_angle(a) for a in angles]
        B = len(angles)
        L = tf.shape[0]
        TF = torch.from_numpy(np.repeat(tf[None, :, :], B, axis=0))
        ID = torch.from_numpy(np.repeat(ids[None, :, :], B, axis=0))
        CF = torch.from_numpy(np.repeat(cf[None, :], B, axis=0))
        # No padding: every row contains the full climb (mask True = padding).
        mask = torch.zeros((B, L), dtype=torch.bool)
        aidx = torch.tensor([ANGLE2IDX[a] for a in angles], dtype=torch.long)
        ascal = torch.tensor([a / 90.0 for a in angles], dtype=torch.float32)
        with torch.no_grad():
            pred, _logb, logits = self.model(TF, ID, CF, aidx, ascal, mask)
            probs = torch.softmax(logits, dim=-1)
        return pred.cpu().numpy().astype(np.float64), probs.cpu().numpy().astype(np.float64)

    def _grade_arrays(self, pidx, role, sid, angle, curve=False, source='frames',
                      frames=None, climb_uuid=None, climb_name=None):
        angle = validate_angle(angle)
        n = len(pidx)
        tf, ids, cf, cf_raw = featurize(pidx, role, sid,
                                        self.placements.x_m[pidx], self.placements.y_m[pidx])
        rc = {name: int(np.sum(role == r)) for r, name in enumerate(ROLE_NAMES)}
        warnings = []
        if n < 2 or n > 60:
            warnings.append(f'climb has {n} holds; training kept climbs with 2..60 holds')
        if rc['start'] < 1:
            warnings.append('no start holds in climb')
        if rc['finish'] < 1:
            warnings.append('no finish holds in climb')

        if curve:
            batch_angles = list(VALID_ANGLES)
            preds, probs_all = self._predict(tf, ids, cf, batch_angles)
            k = batch_angles.index(angle)
            pred = float(preds[k])
            probs = probs_all[k]
        else:
            preds, probs_all = self._predict(tf, ids, cf, [angle])
            pred = float(preds[0])
            probs = probs_all[0]
            batch_angles = None

        res = self._summarize(pred, probs)
        res.update(dict(
            source=source,
            frames=frames,
            climb_uuid=climb_uuid,
            climb_name=climb_name,
            n_holds=int(n),
            role_counts=rc,
            warnings=warnings,
            angle=int(angle),
        ))
        if curve:
            curve_out = []
            for j, a in enumerate(batch_angles):
                sub = self._summarize(float(preds[j]), probs_all[j])
                curve_out.append(dict(
                    angle=int(a),
                    predicted_difficulty_average=float(preds[j]),
                    grade_id=sub['grade_id'],
                    boulder_name=sub['boulder_name'],
                    v_grade=sub['v_grade'],
                    v_grade_int=sub['v_grade_int'],
                ))
            res['curve'] = curve_out
        return res

    def _summarize(self, pred, probs):
        gid = int(np.clip(np.rint(pred), 10, 33))
        info = self.grades.info(gid)
        v_int = self.grades.v_of_grade_id(gid)
        low, high = max(0, v_int - 1), v_int + 1
        dist = []
        pm1_v_prob = 0.0
        for b in range(N_BINS):
            did = 10 + b
            p = float(probs[b])
            dinfo = self.grades.info(did)
            vb = self.grades.v_of_grade_id(did)
            if low <= vb <= high:
                pm1_v_prob += p
            dist.append(dict(
                bin=b, grade_id=did, boulder_name=dinfo['boulder_name'],
                v_grade=f'V{vb}', probability=p,
            ))
        lo_i = max(0, gid - 10 - 1)
        hi_i = min(N_BINS - 1, gid - 10 + 1)
        pm1_id_prob = float(probs[lo_i:hi_i + 1].sum())
        top = sorted(dist, key=lambda d: d['probability'], reverse=True)[:3]
        return dict(
            predicted_difficulty_average=float(pred),
            grade_id=gid,
            boulder_name=info['boulder_name'],
            v_grade=f'V{v_int}',
            v_grade_int=v_int,
            pm1_v=dict(low=f'V{low}', high=f'V{high}', probability=float(pm1_v_prob)),
            pm1_grade_id_probability=pm1_id_prob,
            top_bins=top,
            distribution=dist,
        )

    # ------------------------------------------------------------------ public API
    def grade_frames(self, frames: str, angle: int = 40, curve: bool = False):
        angle = validate_angle(angle)
        toks = parse_frames(frames, self.placements)
        pidx = np.array([t[0] for t in toks], dtype=np.int64)
        role = np.array([t[1] for t in toks], dtype=np.int64)
        sid = np.array([t[2] for t in toks], dtype=np.int64)
        return self._grade_arrays(pidx, role, sid, angle, curve=curve, source='frames',
                                  frames=frames)

    def grade_frames_file(self, path: Path | str, angle: int = 40, curve: bool = False):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f'frames file not found: {path}')
        frames = path.read_text().strip()
        res = self.grade_frames(frames, angle, curve=curve)
        res['source'] = 'frames-file'
        res['frames_file'] = str(path)
        return res

    def grade_climb_uuid(self, uuid: str, angle: int = 40, curve: bool = False):
        angle = validate_angle(angle)
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError('pandas is required for --climb-uuid') from exc
        if not CLIMBS_PARQUET.exists():
            raise FileNotFoundError(f'climbs parquet not found: {CLIMBS_PARQUET}')
        if not TOKENS_NPZ.exists():
            raise FileNotFoundError(f'tokens npz not found: {TOKENS_NPZ}')
        climbs = pd.read_parquet(CLIMBS_PARQUET, columns=['uuid', 'climb_idx', 'name'])
        m = climbs['uuid'].astype(str).str.lower() == str(uuid).lower()
        if not m.any():
            raise ValueError(f'climb uuid not found in {CLIMBS_PARQUET}: {uuid!r}')
        row = climbs.loc[m].iloc[0]
        ci = int(row['climb_idx'])
        tok = np.load(TOKENS_NPZ)
        off = tok['offsets']
        a, b = int(off[ci]), int(off[ci + 1])
        pidx = tok['placement'][a:b].astype(np.int64)
        role = tok['role'][a:b].astype(np.int64)
        sid = tok['set_id'][a:b].astype(np.int64)
        return self._grade_arrays(pidx, role, sid, angle, curve=curve, source='climb-uuid',
                                  climb_uuid=str(row['uuid']), climb_name=str(row.get('name', '')))


# ---------------------------------------------------------------------- output
def format_text(res: dict, bar_width: int = 40) -> str:
    lines = []
    if res.get('frames') is not None:
        f = str(res['frames'])
        shown = f if len(f) <= 120 else f[:117] + '...'
        if res.get('source') == 'frames-file' and res.get('frames_file'):
            lines.append(f'Frames ({res["frames_file"]}): {shown}')
        else:
            lines.append(f'Frames: {shown}')
    elif res.get('climb_uuid'):
        extra = f" ({res['climb_name']})" if res.get('climb_name') else ''
        lines.append(f'Climb: {res["climb_uuid"]}{extra}')
    rc = res['role_counts']
    lines.append(f"Holds: {res['n_holds']} (start {rc['start']}, hand {rc['hand']}, "
                 f"finish {rc['finish']}, foot {rc['foot']})")
    for w in res.get('warnings', []):
        lines.append(f'Warning: {w}')
    lines.append('')
    lines.append(f"Angle: {res['angle']}°")
    lines.append('')
    lines.append(f"Predicted difficulty_average: {res['predicted_difficulty_average']:.2f}")
    lines.append(f"  grade: difficulty id {res['grade_id']} = {res['boulder_name']}  "
                 f"({res['v_grade']})")
    pm = res['pm1_v']
    lines.append(f"  ±1 V: {pm['low']}–{pm['high']}  "
                 f"(P(V in {pm['low']}..{pm['high']}) = {pm['probability']:.3f}; "
                 f"P(±1 grade id) = {res['pm1_grade_id_probability']:.3f})")
    top = res.get('top_bins') or []
    if top:
        lines.append('  most likely: ' + ', '.join(
            f"{t['boulder_name']} ({t['v_grade']}) {t['probability']:.3f}" for t in top))
    lines.append('')
    lines.append('24-bin grade distribution (difficulty ids 10..33):')
    lines.append('    id  grade       V     prob   bar')
    for d in res['distribution']:
        p = d['probability']
        bar = '█' * int(round(p * bar_width))
        lines.append(f"  {d['grade_id']:3d}  {d['boulder_name']:<10}  {d['v_grade']:<4}  "
                     f"{p:6.3f}  {bar}")
    if res.get('curve'):
        lines.append('')
        lines.append('Angle curve (predicted difficulty at all 15 angles):')
        lines.append('  angle   pred   grade       V    bar')
        for c in res['curve']:
            pred = float(c['predicted_difficulty_average'])
            frac = float(np.clip((pred - 10.0) / 20.0, 0.0, 1.0))
            bar = '█' * int(round(frac * 24))
            mark = '*' if c['angle'] == res['angle'] else ' '
            lines.append(f"  {c['angle']:4d}°{mark} {pred:5.2f}   {c['boulder_name']:<10}  "
                         f"{c['v_grade']:<4}  {bar}")
    return '\n'.join(lines)


# ---------------------------------------------------------------------- CLI
EPILOG = """examples:
  # grade a climb at 40 degrees
  python app/grade.py --frames 'p1192r42p1200r43p1198r44p1204r15' --angle 40
  # also print the predicted difficulty curve for all 15 angles
  python app/grade.py --frames 'p1192r42p1200r43p1198r44p1204r15' --angle 40 --curve
  # read frames from a file / look up a climb uuid from data/processed/climbs.parquet
  python app/grade.py --frames-file climb.txt --angle 40
  python app/grade.py --climb-uuid CD93620303194BF1929DA62D83899D7A --angle 40 --json
"""


def build_parser():
    p = argparse.ArgumentParser(
        description='Grade a Kilter Board climb with the fine-tuned SetEncoder model.',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=EPILOG,
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--frames', help="frames string, e.g. 'p1192r42p1200r43...'")
    g.add_argument('--frames-file', help='file containing a frames string')
    g.add_argument('--climb-uuid', help='climb uuid from data/processed/climbs.parquet')
    p.add_argument('--angle', type=int, default=40,
                   help='wall angle in degrees: %s (default 40)' % VALID_ANGLES)
    p.add_argument('--curve', action='store_true',
                   help='also predict difficulty at all 15 angles')
    p.add_argument('--json', action='store_true', dest='as_json',
                   help='emit JSON instead of human-readable text')
    p.add_argument('--ckpt', default=str(DEFAULT_CKPT), help='model checkpoint path')
    p.add_argument('--placements', default=str(DEFAULT_PLACEMENTS),
                   help='placements.csv path')
    p.add_argument('--grades', default=str(DEFAULT_GRADES),
                   help='difficulty_grades.csv path')
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.angle not in ANGLE2IDX:
        parser.error(f'argument --angle: must be one of {VALID_ANGLES} (got {args.angle})')
    try:
        grader = Grader(ckpt=args.ckpt, placements_path=args.placements,
                        grades_path=args.grades)
        if args.frames is not None:
            res = grader.grade_frames(args.frames, args.angle, curve=args.curve)
        elif args.frames_file is not None:
            res = grader.grade_frames_file(args.frames_file, args.angle, curve=args.curve)
        else:
            res = grader.grade_climb_uuid(args.climb_uuid, args.angle, curve=args.curve)
    except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    if args.as_json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(format_text(res))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
