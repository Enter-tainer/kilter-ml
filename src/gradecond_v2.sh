#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
OUTDIR="$(cd .. && pwd)/data/processed_v2"

# grade-conditioned masked-hold pretraining ("feed difficulty into pretraining")
KILTER_OUT=$OUTDIR $PY pretrain.py --dim 128 --layers 4 --epochs 12 --batch 512 --lr 5e-4 --seed 0 \
    --soft --grade-cond --out ckpt/mlm_soft_gc_v2.pt > ../results/pretrain_soft_gc_v2.log 2>&1

BASE="--batch 512 --lr 5e-4 --epochs 15 --dim 128 --layers 4 --swiglu --attnres --emb-norm --data-dir ../data/processed_v2"
$PY train.py $BASE --seed 0 --pretrained ../ckpt/mlm_soft_gc_v2.pt --tag v2_final_gc
$PY train.py $BASE --seed 1 --pretrained ../ckpt/mlm_soft_gc_v2.pt --tag v2_final_gc
