#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
B="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0"
$PY mix_train.py $B --pretrained ../ckpt/mlm_soft_v2.pt --tag mix_kt_mlminit
$PY mix_train.py $B --tag mix_kt_scratch
