#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
BASE="--batch 512 --lr 5e-4 --epochs 15 --dim 128 --layers 4 --swiglu --attnres --emb-norm"

# H11: distributional (heteroscedastic Laplace NLL) head, scratch and from soft-MLM pretrain
$PY train.py $BASE --seed 0 --nll --tag nll_d128_L4
$PY train.py $BASE --seed 1 --nll --tag nll_d128_L4
$PY train.py $BASE --seed 0 --nll --pretrained ../ckpt/mlm_soft.pt --tag ft_mlmsoft_nll_d128_L4
$PY train.py $BASE --seed 1 --nll --pretrained ../ckpt/mlm_soft.pt --tag ft_mlmsoft_nll_d128_L4
