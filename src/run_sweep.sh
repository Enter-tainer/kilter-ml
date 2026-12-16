#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
COMMON="--batch 512 --lr 5e-4 --epochs 15"

$PY train.py $COMMON --dim 128 --layers 4 --seed 1 --tag base_d128_L4
$PY train.py $COMMON --dim 128 --layers 4 --seed 2 --tag base_d128_L4
$PY train.py $COMMON --dim 128 --layers 4 --seed 0 --no-ids --tag noids_d128_L4
$PY train.py $COMMON --dim 128 --layers 4 --seed 0 --pid-dropout 0.5 --tag piddrop50_d128_L4
$PY train.py $COMMON --dim 64  --layers 2 --seed 0 --tag d64_L2
$PY train.py $COMMON --dim 64  --layers 4 --seed 0 --tag d64_L4
$PY train.py $COMMON --dim 128 --layers 2 --seed 0 --tag d128_L2
$PY train.py $COMMON --dim 192 --layers 4 --seed 0 --tag d192_L4
