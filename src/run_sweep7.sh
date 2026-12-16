#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
BASE="--batch 512 --lr 5e-4 --epochs 15 --dim 128 --layers 4 --swiglu --attnres --emb-norm"

# pretrained + afilm + pool-mean (head now re-initialised on shape mismatch)
$PY train.py $BASE --seed 0 --pretrained ../ckpt/mlm_pretrain.pt --angle-film --pool mean --tag ft_mlm_afp_d128_L4
$PY train.py $BASE --seed 1 --pretrained ../ckpt/mlm_pretrain.pt --angle-film --pool mean --tag ft_mlm_afp_d128_L4

# third seed soft MLM
$PY train.py $BASE --seed 2 --pretrained ../ckpt/mlm_soft.pt --tag ft_mlmsoft_d128_L4

# d192 MLM pretraining -> fine-tune (does pretrain + big model stack?)
$PY pretrain.py --dim 192 --layers 4 --epochs 12 --batch 512 --lr 5e-4 --seed 0 --out ckpt/mlm_d192_L4.pt > ../results/pretrain_d192.log 2>&1
$PY train.py $BASE --dim 192 --layers 4 --seed 0 --pretrained ../ckpt/mlm_d192_L4.pt --tag ft_mlm_d192_L4

# compute control: scratch, double epochs (is the MLM gain just more steps?)
$PY train.py $BASE --seed 0 --epochs 30 --tag long30_d128_L4
