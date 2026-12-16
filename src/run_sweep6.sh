#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
BASE="--batch 512 --lr 5e-4 --epochs 15 --dim 128 --layers 4 --swiglu --attnres --emb-norm"

# 1) soft-target (distance kernel) MLM pretraining + fine-tune
$PY pretrain.py --dim 128 --layers 4 --epochs 12 --batch 512 --lr 5e-4 --seed 0 --soft --out ckpt/mlm_soft.pt > ../results/pretrain_soft.log 2>&1
$PY train.py $BASE --seed 0 --pretrained ../ckpt/mlm_soft.pt --tag ft_mlmsoft_d128_L4
$PY train.py $BASE --seed 1 --pretrained ../ckpt/mlm_soft.pt --tag ft_mlmsoft_d128_L4

# 2) third seed for the hard-CE MLM fine-tune + combo with afilm/poolmean
$PY train.py $BASE --seed 2 --pretrained ../ckpt/mlm_pretrain.pt --tag ft_mlm_d128_L4
$PY train.py $BASE --seed 0 --pretrained ../ckpt/mlm_pretrain.pt --angle-film --pool mean --tag ft_mlm_afp_d128_L4

# 3) coordinate frame ablations (scratch, combo)
$PY train.py $BASE --seed 0 --coord-mode rel     --tag rel_d128_L4
$PY train.py $BASE --seed 0 --coord-mode world3d --tag w3d_d128_L4

# 4) leave-one-angle-out: train only on 40 deg, test all angles
$PY train.py $BASE --seed 0 --train-angle 40 --tag loao40_d128_L4
$PY train.py $BASE --seed 0 --train-angle 40 --coord-mode world3d --tag loao40_w3d_d128_L4
