#!/usr/bin/env python3
"""Self-test for app/grade.py.

Run with the project python environment:
    python app/test_grader.py

What it verifies:
1. The checkpoint loads into SetEncoder with the documented config.
2. Reconstructed frames strings reproduce the stored token/climb features
   byte-for-byte (float32 exact) for a sample of climbs.
3. ~60 rows from results/preds_final_s0.npz are reproduced through the full
   frames -> parse -> featurize -> model pipeline within 0.02 MAE.
4. End-to-end CLI behaviour: text output, --json schema, --curve consistency,
   --frames-file, --climb-uuid and error handling.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'app'
PROCESSED = ROOT / 'data' / 'processed'
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))


def _load_grade_module():
    spec = importlib.util.spec_from_file_location('kilter_grade_cli', APP / 'grade.py')
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load_grade_module()

N_VALID_ROWS = 60
MAE_TOL = 0.02  # task tolerance vs saved test preds

_CHECKS = []


def check(name, fn):
    try:
        info = fn()
        _CHECKS.append((name, True, info or ''))
        print(f'[PASS] {name}' + (f' — {info}' if info else ''), flush=True)
        return True
    except Exception as exc:  # noqa: BLE001
        _CHECKS.append((name, False, f'{type(exc).__name__}: {exc}'))
        print(f'[FAIL] {name} — {type(exc).__name__}: {exc}', flush=True)
        traceback.print_exc()
        return False


def run_cli(*args, timeout=180):
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)  # same intent as `env -u PYTHONPATH`
    cmd = [sys.executable, str(APP / 'grade.py'), *[str(a) for a in args]]
    return subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True,
                          timeout=timeout)


class Data:
    def __init__(self):
        self.grader = G.Grader()
        tok = np.load(PROCESSED / 'tokens.npz')
        self.off = tok['offsets']
        self.tok = tok
        self.tfeat = np.load(PROCESSED / 'token_feats.npy')
        self.cfeat = np.load(PROCESSED / 'climb_feats.npy')
        self.npz = np.load(ROOT / 'results' / 'preds_final_s0.npz')
        self.test_ci = self.npz['test_climb_idx']
        self.test_ang = self.npz['test_angle']
        self.test_pred = self.npz['test_pred']
        self.test_y = self.npz['test_y']
        self._frames_cache = {}

    def climb_tokens(self, ci):
        a, b = int(self.off[ci]), int(self.off[ci + 1])
        pidx = self.tok['placement'][a:b].astype(np.int64)
        role = self.tok['role'][a:b].astype(np.int64)
        sid = self.tok['set_id'][a:b].astype(np.int64)
        return pidx, role, sid

    def frames_for_climb(self, ci):
        ci = int(ci)
        if ci not in self._frames_cache:
            pidx, role, _sid = self.climb_tokens(ci)
            parts = []
            for pi, r in zip(pidx, role):
                pid = int(self.grader.placements.placement_ids[int(pi)])
                parts.append(f'p{pid}r{G.ROLE_IDS[int(r)]}')
            self._frames_cache[ci] = ''.join(parts)
        return self._frames_cache[ci]


def main():
    print(f'python: {sys.executable}')
    print(f'checkpoint: {G.DEFAULT_CKPT}')
    data = None
    try:
        data = Data()
    except Exception as exc:  # noqa: BLE001
        print(f'[FAIL] setup — {type(exc).__name__}: {exc}')
        traceback.print_exc()
        return 1

    grader = data.grader

    # ------------------------------------------------------------------ checks
    def check_model_load():
        cfg = grader.model.cfg
        assert cfg['dim'] == 128 and cfg['layers'] == 4 and cfg['heads'] == 4, cfg
        assert cfg['swiglu'] and cfg['attnres'] and cfg['emb_norm'], cfg
        assert cfg['use_ids'] and cfg['use_mask_flag'] and cfg['pool'] == 'cls_mean', cfg
        assert not cfg['qk_norm'] and not cfg['layerscale'] and not cfg['shortconv'], cfg
        assert not cfg['angle_film'] and not cfg['nll'], cfg
        n_params = sum(p.numel() for p in grader.model.parameters())
        return f'config OK, {n_params / 1e6:.2f}M params'

    def check_feature_equivalence():
        climbs = np.unique(data.test_ci)[:25]
        max_tf = max_cf = 0.0
        for ci in climbs:
            ci = int(ci)
            frames = data.frames_for_climb(ci)
            toks = G.parse_frames(frames, grader.placements)
            pidx = np.array([t[0] for t in toks], dtype=np.int64)
            role = np.array([t[1] for t in toks], dtype=np.int64)
            sid = np.array([t[2] for t in toks], dtype=np.int64)
            tf, ids, cf, _ = G.featurize(pidx, role, sid,
                                         grader.placements.x_m[pidx],
                                         grader.placements.y_m[pidx])
            a, b = int(data.off[ci]), int(data.off[ci + 1])
            tf_ref = data.tfeat[a:b].copy()
            tf_ref[:, :5] /= 4.0
            cf_ref = data.cfeat[ci].copy()
            cf_ref[0] /= 30.0
            cf_ref[1] /= 20.0
            cf_ref[2] /= 20.0
            cf_ref[3:] /= 4.0
            ids_ref = np.stack([
                data.tok['placement'][a:b].astype(np.int64),
                data.tok['role'][a:b].astype(np.int64),
                data.tok['set_id'][a:b].astype(np.int64),
            ], axis=1)
            assert np.array_equal(pidx, ids_ref[:, 0]), f'pid order mismatch climb {ci}'
            assert np.array_equal(role, ids_ref[:, 1]), f'role mismatch climb {ci}'
            assert np.array_equal(sid, ids_ref[:, 2]), f'set id mapping mismatch climb {ci}'
            max_tf = max(max_tf, float(np.abs(tf - tf_ref).max()))
            max_cf = max(max_cf, float(np.abs(cf - cf_ref).max()))
        assert max_tf < 1e-6, f'token feature max diff {max_tf}'
        assert max_cf < 1e-6, f'climb feature max diff {max_cf}'
        return f'{len(climbs)} climbs, max token diff {max_tf:.2e}, max climb diff {max_cf:.2e}'

    def check_reproduce_saved_preds():
        n_rows = len(data.test_ci)
        sel = np.unique(np.rint(np.linspace(0, n_rows - 1, N_VALID_ROWS)).astype(int))
        diffs = []
        for i in sel:
            ci = int(data.test_ci[i])
            ang = int(data.test_ang[i])
            res = grader.grade_frames(data.frames_for_climb(ci), ang)
            pred = res['predicted_difficulty_average']
            diffs.append(abs(pred - float(data.test_pred[i])))
            if i == sel[0]:
                total = sum(d['probability'] for d in res['distribution'])
                assert abs(total - 1.0) < 1e-4, f'probabilities sum to {total}'
                assert len(res['distribution']) == 24
        diffs = np.asarray(diffs, dtype=np.float64)
        mae = float(diffs.mean())
        mx = float(diffs.max())
        assert mae <= MAE_TOL, f'MAE {mae:.4f} exceeds {MAE_TOL}'
        assert mx <= 0.1, f'max abs diff {mx:.4f} unexpectedly large'
        return (f'{len(sel)} rows, MAE {mae:.5f}, max abs diff {mx:.5f} '
                f'(tol {MAE_TOL})')

    def check_grade_mapping():
        # rounded id -> V grade must match difficulty_grades.csv; ±1 V range is around it.
        frames = data.frames_for_climb(int(data.test_ci[0]))
        res = grader.grade_frames(frames, int(data.test_ang[0]))
        info = grader.grades.info(res['grade_id'])
        assert res['boulder_name'] == info['boulder_name']
        v = int(grader.grades.v_of_grade_id(res['grade_id']))
        assert res['v_grade'] == f'V{v}' and res['v_grade_int'] == v
        assert res['pm1_v']['low'] == f'V{max(0, v - 1)}'
        assert res['pm1_v']['high'] == f'V{v + 1}'
        expected_gid = int(np.clip(np.rint(res['predicted_difficulty_average']), 10, 33))
        assert res['grade_id'] == expected_gid
        return (f"pred {res['predicted_difficulty_average']:.2f} -> id {res['grade_id']} "
                f"{res['boulder_name']} ({res['v_grade']}), ±1 V {res['pm1_v']['low']}–"
                f"{res['pm1_v']['high']}")

    # pick one concrete row for CLI checks
    row_i = int(np.unique(np.rint(np.linspace(0, len(data.test_ci) - 1, N_VALID_ROWS))
                          .astype(int))[0])
    cli_ci = int(data.test_ci[row_i])
    cli_ang = int(data.test_ang[row_i])
    cli_frames = data.frames_for_climb(cli_ci)
    cli_ref = float(data.test_pred[row_i])
    cli_state = {}

    def check_cli_json():
        r = run_cli('--frames', cli_frames, '--angle', cli_ang, '--json')
        assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
        res = json.loads(r.stdout)
        for key in ('predicted_difficulty_average', 'grade_id', 'boulder_name', 'v_grade',
                    'pm1_v', 'distribution', 'top_bins', 'role_counts', 'n_holds', 'angle'):
            assert key in res, f'missing key {key}'
        assert res['angle'] == cli_ang
        assert res['n_holds'] == len(G.parse_frames(cli_frames, grader.placements))
        assert abs(res['predicted_difficulty_average'] - cli_ref) <= MAE_TOL
        assert len(res['distribution']) == 24
        assert [d['grade_id'] for d in res['distribution']] == list(range(10, 34))
        p_sum = sum(d['probability'] for d in res['distribution'])
        assert abs(p_sum - 1.0) < 1e-4, f'json probs sum {p_sum}'
        assert all(0.0 <= d['probability'] <= 1.0 for d in res['distribution'])
        cli_state['json'] = res
        return (f'pred {res["predicted_difficulty_average"]:.3f} vs saved '
                f'{cli_ref:.3f} (diff {abs(res["predicted_difficulty_average"] - cli_ref):.4f})')

    def check_cli_text():
        r = run_cli('--frames', cli_frames, '--angle', cli_ang)
        assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
        out = r.stdout
        for needle in ('Predicted difficulty_average:', '24-bin grade distribution',
                       '±1 V:', 'Holds:', f'Angle: {cli_ang}°'):
            assert needle in out, f'missing {needle!r} in text output'
        assert out.count('\n') > 25
        return f'{len(out.splitlines())} lines of text output'

    def check_cli_curve():
        r = run_cli('--frames', cli_frames, '--angle', cli_ang, '--curve', '--json')
        assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
        res = json.loads(r.stdout)
        curve = res.get('curve')
        assert isinstance(curve, list) and len(curve) == 15, 'curve must have 15 angles'
        assert [c['angle'] for c in curve] == list(range(0, 75, 5))
        k = [c['angle'] for c in curve].index(cli_ang)
        assert abs(curve[k]['predicted_difficulty_average']
                   - res['predicted_difficulty_average']) < 1e-5
        # compare a few curve points against separate single-angle API calls
        for a in (0, 35, 70):
            single = grader.grade_frames(cli_frames, a)['predicted_difficulty_average']
            got = curve[a // 5]['predicted_difficulty_average']
            assert abs(single - got) < 1e-3, f'curve mismatch at {a}: {got} vs {single}'
        # text --curve includes the curve section and marks the selected angle
        rt = run_cli('--frames', cli_frames, '--angle', cli_ang, '--curve')
        assert rt.returncode == 0, f'exit {rt.returncode}: {rt.stderr}'
        assert 'Angle curve' in rt.stdout
        assert f'{cli_ang:4d}°*' in rt.stdout
        cli_state['curve'] = curve
        return f'curve[0]={curve[0]["predicted_difficulty_average"]:.2f}, ' \
               f'curve[70]={curve[-1]["predicted_difficulty_average"]:.2f}, ' \
               f'angle {cli_ang}={res["predicted_difficulty_average"]:.2f}'

    def check_cli_frames_file():
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False,
                                         encoding='utf-8') as f:
            f.write(cli_frames + '\n')
            tmp = Path(f.name)
        try:
            r = run_cli('--frames-file', tmp, '--angle', cli_ang, '--json')
            assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
            res = json.loads(r.stdout)
            ref = cli_state.get('json')
            if ref is None:
                ref_r = run_cli('--frames', cli_frames, '--angle', cli_ang, '--json')
                assert ref_r.returncode == 0, ref_r.stderr
                ref = json.loads(ref_r.stdout)
            assert res['source'] == 'frames-file'
            assert abs(res['predicted_difficulty_average']
                       - ref['predicted_difficulty_average']) < 1e-5
            return f'frames-file pred {res["predicted_difficulty_average"]:.3f}'
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass

    def check_cli_climb_uuid():
        import pandas as pd
        climbs = pd.read_parquet(PROCESSED / 'climbs.parquet',
                                 columns=['uuid', 'climb_idx', 'name'])
        sub = climbs[climbs.climb_idx == cli_ci]
        assert len(sub) >= 1, f'no climb row for climb_idx {cli_ci}'
        uuid = str(sub.iloc[0]['uuid'])
        r = run_cli('--climb-uuid', uuid, '--angle', cli_ang, '--json')
        assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
        res = json.loads(r.stdout)
        assert res['climb_uuid'] == uuid
        assert res['source'] == 'climb-uuid'
        assert abs(res['predicted_difficulty_average'] - cli_ref) <= MAE_TOL, \
            f"uuid pred {res['predicted_difficulty_average']} vs saved {cli_ref}"
        ref = cli_state.get('json')
        if ref is not None:
            assert abs(res['predicted_difficulty_average']
                       - ref['predicted_difficulty_average']) < 1e-3
        return f'uuid {uuid[:8]}... pred {res["predicted_difficulty_average"]:.3f}'

    def check_cli_errors():
        bad_angle = run_cli('--frames', cli_frames, '--angle', 42)
        assert bad_angle.returncode != 0, 'invalid angle should fail'
        assert 'angle' in bad_angle.stderr.lower()
        bad_pid = run_cli('--frames', 'p999999r42p1073r13', '--angle', 40)
        assert bad_pid.returncode != 0, 'unknown placement should fail'
        assert 'unknown placement' in bad_pid.stderr.lower()
        bad_frames = run_cli('--frames', 'not-a-frames-string', '--angle', 40)
        assert bad_frames.returncode != 0, 'garbage frames should fail'
        assert 'no p<id>r<role>' in bad_frames.stderr
        bad_role = run_cli('--frames', 'p1073r99', '--angle', 40)
        assert bad_role.returncode != 0, 'unknown role should fail'
        assert 'unknown role' in bad_role.stderr.lower()
        bad_uuid = run_cli('--climb-uuid', '00000000-0000-0000-0000-000000000000',
                           '--angle', 40)
        assert bad_uuid.returncode != 0, 'unknown uuid should fail'
        assert 'not found' in bad_uuid.stderr.lower()
        return 'invalid angle / placement / role / frames / uuid all rejected'

    check('model loads with documented checkpoint config', check_model_load)
    check('featurizer matches stored token_feats/climb_feats', check_feature_equivalence)
    check('grade id / V grade / ±1 V mapping', check_grade_mapping)
    check(f'{N_VALID_ROWS} test rows reproduce saved preds (MAE <= {MAE_TOL})',
          check_reproduce_saved_preds)
    check('CLI --json output vs saved pred', check_cli_json)
    check('CLI text output format', check_cli_text)
    check('CLI --curve consistency', check_cli_curve)
    check('CLI --frames-file', check_cli_frames_file)
    check('CLI --climb-uuid', check_cli_climb_uuid)
    check('CLI error handling', check_cli_errors)

    failed = [c for c in _CHECKS if not c[1]]
    print('')
    print(f'{len(_CHECKS) - len(failed)}/{len(_CHECKS)} checks passed')
    if failed:
        for name, _, info in failed:
            print(f'  FAILED: {name}: {info}')
        return 1
    print('ALL CHECKS PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
