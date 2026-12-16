#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
OUTDIR="$(cd .. && pwd)/data/processed_v2"

KILTER_OUT=$OUTDIR $PY pretrain.py --dim 128 --layers 4 --epochs 12 --batch 512 --lr 5e-4 --seed 0 \
    --soft --out ckpt/mlm_soft_v2.pt > ../results/pretrain_soft_v2.log 2>&1

BASE="--batch 512 --lr 5e-4 --epochs 15 --dim 128 --layers 4 --swiglu --attnres --emb-norm --data-dir ../data/processed_v2"
$PY train.py $BASE --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tag v2_final --save-preds ../results/preds_v2_s0.npz --save-model ../ckpt/final_v2_s0.pt --eval-train
$PY train.py $BASE --seed 1 --pretrained ../ckpt/mlm_soft_v2.pt --tag v2_final
$PY train.py $BASE --seed 2 --pretrained ../ckpt/mlm_soft_v2.pt --tag v2_final
