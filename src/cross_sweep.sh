#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
BASE="--batch 512 --lr 5e-4 --epochs 15 --dim 128 --layers 4 --swiglu --attnres --emb-norm --data-dir ../data/cross/tension/processed"

$PY train.py $BASE --seed 0 --tag ten_scratch
$PY train.py $BASE --seed 1 --tag ten_scratch
$PY train.py $BASE --seed 0 --pretrained ../ckpt/mlm_soft.pt --tag ten_ft_mlm
$PY train.py $BASE --seed 1 --pretrained ../ckpt/mlm_soft.pt --tag ten_ft_mlm
$PY train.py $BASE --seed 0 --pretrained ../ckpt/final_s0.pt --tag ten_ft_kfinal

# few-shot (5% of Tension train rows): scratch vs kilter pretrained inits
$PY train.py $BASE --seed 0 --frac-train 0.05 --tag ten_scratch_f05
$PY train.py $BASE --seed 0 --frac-train 0.05 --pretrained ../ckpt/mlm_soft.pt --tag ten_ft_mlm_f05
$PY train.py $BASE --seed 0 --frac-train 0.05 --pretrained ../ckpt/final_s0.pt --tag ten_ft_kfinal_f05
