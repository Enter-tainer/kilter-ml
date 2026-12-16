#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
TDIR="../data/cross/tension/processed"
BASE="--batch 512 --lr 5e-4 --epochs 15 --dim 128 --layers 4 --swiglu --attnres --emb-norm --data-dir $TDIR"

# full-data extra seeds for Kilter-supervised init (3 seeds total across runs)
$PY train.py $BASE --seed 1 --pretrained ../ckpt/final_s0.pt --tag ten_ft_kfinal
$PY train.py $BASE --seed 2 --pretrained ../ckpt/final_s0.pt --tag ten_ft_kfinal

# step-matched 10% few-shot: full run = 15 ep x ceil(21416/512)=42 steps = 630 steps.
# 10% rows = 2142, batch 64 -> 34 steps/epoch -> 19 epochs = 646 steps (same schedule budget).
FEW="--batch 64 --lr 5e-4 --epochs 19 --dim 128 --layers 4 --swiglu --attnres --emb-norm --data-dir $TDIR --frac-train 0.10"
$PY train.py $FEW --seed 0 --tag ten_scratch_f10
$PY train.py $FEW --seed 0 --pretrained ../ckpt/mlm_soft.pt --tag ten_ft_mlm_f10
$PY train.py $FEW --seed 0 --pretrained ../ckpt/final_s0.pt --tag ten_ft_kfinal_f10
