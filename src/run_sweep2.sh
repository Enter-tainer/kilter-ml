#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
COMMON="--batch 512 --lr 5e-4 --epochs 15 --dim 128 --layers 4"

$PY train.py $COMMON --seed 0 --tag base_d128_L4
$PY train.py $COMMON --seed 0 --ce-weight 0   --tag ce0_d128_L4
$PY train.py $COMMON --seed 0 --ce-weight 1.0 --tag ce1_d128_L4
$PY train.py $COMMON --seed 0 --weighting none --tag wnone_d128_L4
$PY train.py $COMMON --seed 0 --weighting log  --tag wlog_d128_L4
$PY train.py $COMMON --seed 0 --qk-norm  --tag qknorm_d128_L4
$PY train.py $COMMON --seed 0 --swiglu   --tag swiglu_d128_L4
$PY train.py $COMMON --seed 0 --emb-norm --tag embnorm_d128_L4
$PY train.py $COMMON --seed 0 --layerscale --tag layerscale_d128_L4
$PY train.py $COMMON --seed 0 --attnres  --tag attnres_d128_L4
$PY train.py $COMMON --seed 0 --shortconv --tag shortconv_d128_L4
