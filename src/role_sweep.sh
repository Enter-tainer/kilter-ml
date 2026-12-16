#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
B="--batch 512 --lr 5e-4 --epochs 15 --dim 128 --layers 4 --swiglu --attnres --emb-norm --data-dir ../data/processed_v2 --pretrained ../ckpt/mlm_soft_v2.pt --seed 0"
for m in no_foot_role no_startfinish no_roles heuristic; do
  $PY train.py $B --role-mode $m --tag v2_role_$m
done
