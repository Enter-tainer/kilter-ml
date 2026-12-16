#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
BASE="--batch 512 --lr 5e-4 --epochs 15 --dim 128 --layers 4 --swiglu --attnres --emb-norm"

# confirm d192 L4 grid winner (seed0 already tagged g_d192_L4)
$PY train.py $BASE --dim 192 --layers 4 --seed 1 --tag g_d192_L4
$PY train.py $BASE --dim 192 --layers 4 --seed 2 --tag g_d192_L4

# angle-film + pool-mean confirmations at d128
$PY train.py $BASE --seed 1 --angle-film --tag afilm_d128_L4
$PY train.py $BASE --seed 2 --angle-film --tag afilm_d128_L4
$PY train.py $BASE --seed 0 --angle-film --pool mean --tag afilm_poolmean_d128_L4
$PY train.py $BASE --seed 1 --angle-film --pool mean --tag afilm_poolmean_d128_L4
$PY train.py $BASE --dim 192 --layers 4 --seed 0 --angle-film --tag afilm_d192_L4

# H9: MLM pretrained -> fine-tune (full) and linear probe (frozen encoder)
$PY train.py $BASE --seed 0 --pretrained ../ckpt/mlm_pretrain.pt --tag ft_mlm_d128_L4
$PY train.py $BASE --seed 1 --pretrained ../ckpt/mlm_pretrain.pt --tag ft_mlm_d128_L4
$PY train.py $BASE --seed 0 --pretrained ../ckpt/mlm_pretrain.pt --freeze-encoder --tag probe_mlm_d128_L4
