# Kilter Board grade CLI

`app/grade.py` grades a Kilter Board climb from its `frames` string with the fine-tuned
`SetEncoder` checkpoint at `ckpt/final_s0.pt` (config: `dim=128, layers=4, heads=4,
ff_mult=4, use_ids=True, pool='cls_mean', swiglu=True, attnres=True, emb_norm=True,
use_mask_flag=True`, all other flags off).

At inference time it needs only:

- `ckpt/final_s0.pt` — model weights (loaded with `strict=True`; any key/shape mismatch
  is reported as an error, never silently remapped)
- `data/processed/placements.csv` — placement geometry and set ids (same sorted
  placement-id order as the embedding table built by `src/build_dataset.py`)
- `data/processed/difficulty_grades.csv` — difficulty id ↔ boulder name ↔ V grade
  (same mapping as `src/train.py`)
- `src/models.py` — model definition, imported as-is
- `--climb-uuid` additionally reads `data/processed/climbs.parquet` and
  `data/processed/tokens.npz`

## Environment

Run from the repository root with the project Python (torch + numpy; pandas/pyarrow
only for `--climb-uuid`):

```bash
cd kilter-ml
python app/grade.py --help
```

## Usage examples

Basic grade:

```bash
python app/grade.py \
  --frames 'p1192r42p1200r43p1198r44p1204r15' --angle 40
```

Add the angle–difficulty curve (all 15 angles, 0…70 step 5; `*` marks `--angle`):

```bash
python app/grade.py \
  --frames 'p1181r15p1183r15p1201r15p1203r15p1221r15p1233r15p1239r15p1253r15p1257r15p1264r12p1275r15p1288r15p1300r12p1302r13p1307r15p1321r13p1337r13p1356r13p1391r13p1393r13p1394r14' \
  --angle 45 --curve
```

Read frames from a file (the file's whole contents are stripped and parsed):

```bash
python app/grade.py \
  --frames-file climb.txt --angle 40
```

Look up a climb by UUID from `data/processed/climbs.parquet`:

```bash
python app/grade.py \
  --climb-uuid 0E970CD6839B4544A698FE8ED0B2E1C3 --angle 45 --curve
```

Machine-readable JSON (with the full 24-bin distribution and optional curve):

```bash
python app/grade.py \
  --frames 'p1192r42p1200r43p1198r44p1204r15' --angle 40 --curve --json
```

### Options

| option | meaning |
|---|---|
| `--frames STR` | frames string, e.g. `p1181r15p1302r13...` |
| `--frames-file PATH` | file containing a frames string |
| `--climb-uuid UUID` | climber uuid from `data/processed/climbs.parquet` |
| `--angle N` | wall angle in degrees; must be one of `0,5,10,...,70` (default `40`) |
| `--curve` | also predict difficulty at all 15 angles |
| `--json` | emit JSON instead of text |
| `--ckpt PATH` | override checkpoint path |
| `--placements PATH`, `--grades PATH` | override data tables |

Exactly one of `--frames`, `--frames-file`, `--climb-uuid` is required.

### Frames format

The frames string is a sequence of `p<placement_id>r<role_id>` tokens. Placement ids
are the real Kilter placement ids (`placements.csv`), not embedding indices. Role ids
are mapped to the four model roles using the same families as `src/build_dataset.py`:

| family | role ids |
|---|---|
| start (0) | 12, 20, 24, 28, 32, 42 |
| hand (1) | 13, 21, 25, 29, 33, 43 |
| finish (2) | 14, 22, 26, 30, 34, 44 |
| foot (3) | 15, 23, 27, 31, 35, 45 |

Unknown placement ids, unknown role ids, and empty/garbage frames are rejected with a
non-zero exit code and an error message. Climb-size / missing-start-or-finish issues
are printed as warnings but still graded.

## Sample output

```text
$ python app/grade.py --frames 'p1181r15p1183r15p1201r15p1203r15p1221r15p1233r15p1239r15p1253r15p1257r15p1264r12p1275r15p1288r15p1300r12p1302r13p1307r15p1321r13p1337r13p1356r13p1391r13p1393r13p1394r14' --angle 45
Frames: p1181r15p1183r15p1201r15p1203r15p1221r15p1233r15p1239r15p1253r15p1257r15p1264r12p1275r15p1288r15p1300r12p1302r13p1307...
Holds: 21 (start 2, hand 6, finish 1, foot 12)

Angle: 45°

Predicted difficulty_average: 14.04
  grade: difficulty id 14 = 5b/V1  (V1)
  ±1 V: V0–V2  (P(V in V0..V2) = 0.811; P(±1 grade id) = 0.621)
  most likely: 5a/V1 (V1) 0.215, 5b/V1 (V1) 0.213, 5c/V2 (V2) 0.193

24-bin grade distribution (difficulty ids 10..33):
    id  grade       V     prob   bar
   10  4a/V0       V0     0.014  █
   11  4b/V0       V0     0.062  ██
   ...
   13  5a/V1       V1     0.215  █████████
   14  5b/V1       V1     0.213  █████████
   15  5c/V2       V2     0.193  ████████
   ...
   33  8c+/V16     V16    0.000
```

### What the fields mean

- **Predicted difficulty_average** — direct regression output of the model on the
  Boardsesh `difficulty_average` scale (ids 10..33 map to V0..V16 per
  `difficulty_grades.csv`; higher is harder).
- **grade** — `difficulty_average` rounded and clipped to `[10, 33]`, mapped through
  `difficulty_grades.csv` to `boulder_name` (e.g. `5b/V1`) and V grade.
- **±1 V** — V range `[V-1, V+1]` around the rounded grade (clamped at V0), the total
  probability mass of the 24-bin distribution falling in that V range, and the
  probability mass within ±1 difficulty id.
- **24-bin grade distribution** — softmax of the model's classification head over
  difficulty ids 10..33 in order; probabilities sum to 1.
- **Curve** (`--curve`) — predicted `difficulty_average` for every angle
  `0,5,...,70` from the same featurized climb; the selected angle is marked with `*`.

With `--json`, the same result is emitted with keys `predicted_difficulty_average`,
`grade_id`, `boulder_name`, `v_grade`, `v_grade_int`, `pm1_v`
(`{low, high, probability}`), `pm1_grade_id_probability`, `top_bins`,
`distribution` (24 entries `{bin, grade_id, boulder_name, v_grade, probability}`),
`curve` (if requested), plus `frames`/`climb_uuid`, `n_holds`, `role_counts`,
`warnings`, `angle`.

## Self-test / validation

```bash
python app/test_grader.py
```

The script checks:

1. Checkpoint loads into `SetEncoder` with the documented config.
2. Rebuilding frames strings for 25 test climbs and running them through
   parse → featurize reproduces the stored `token_feats.npy` / `climb_feats.npy`
   exactly (max difference 0).
3. 60 rows sampled from `results/preds_final_s0.npz` are regraded end-to-end through
   the CLI's frames pipeline and compared to `test_pred` (threshold MAE ≤ 0.02;
   current run: MAE ≈ 0.0013, max abs diff ≈ 0.005, consistent with CPU vs
   training-time GPU numerics).
4. CLI behaviour: text format, JSON schema, `--curve` consistency with single-angle
   calls, `--frames-file`, `--climb-uuid`, and error handling for invalid
   angle/placement/role/frames/uuid.

Exit code is 0 only if all checks pass.

## Notes and limitations

- Angles outside `{0,5,...,70}` are rejected; the model has no notion of
  intermediate angles.
- Only layout-1 placements from `data/processed/placements.csv` are supported.
- The CLI grades any valid set of tokens, but the training data kept climbs with
  2..60 holds and at least one start and one finish; warnings are emitted when a
  climb falls outside those ranges.
- Inference runs on CPU with `model.eval()` (dropout off), so results are
  deterministic for a given input.
