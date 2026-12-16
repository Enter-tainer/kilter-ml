#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
BASE="--batch 512 --lr 5e-4 --epochs 15 --swiglu --attnres --emb-norm"

for d in 64 128 192 256; do
  for L in 2 4 6; do
    $PY train.py $BASE --dim $d --layers $L --seed 0 --tag g_d${d}_L${L}
  done
done

$PY train.py $BASE --dim 128 --layers 4 --heads 8     --seed 0 --tag h8_d128_L4
$PY train.py $BASE --dim 128 --layers 4 --pool mean   --seed 0 --tag poolmean_d128_L4
$PY train.py $BASE --dim 128 --layers 4 --angle-film  --seed 0 --tag afilm_d128_L4
$PY train.py $BASE --dim 128 --layers 4 --min-asc 2   --seed 0 --tag minasc2_d128_L4
