#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
B="--dim 128 --layers 4 --batch 512 --lr 5e-4 --epochs 15 --swiglu --attnres --emb-norm --data-dir ../data/processed_v2 --pretrained ../ckpt/mlm_soft_v2.pt --fast --seed 0"
$PY train.py $B --exclude-angle 30 --test-angle 30 --tag hold30_std
$PY train.py $B --exclude-angle 30 --test-angle 30 --angle-param linear --tag hold30_lin
$PY train.py $B --angle-param linear --tag lin_full
