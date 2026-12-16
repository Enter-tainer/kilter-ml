#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
B="--dim 128 --layers 4 --batch 512 --lr 5e-4 --epochs 15 --swiglu --attnres --emb-norm --data-dir ../data/cross/tension/processed --seed 0"
$PY train.py $B --fast --tag tension_base_s0 --save-model ../ckpt/tension_base_s0.pt
$PY train.py $B --mirror-aug 0.5 --tag tension_mirror_s0 --save-model ../ckpt/tension_mirror_s0.pt
