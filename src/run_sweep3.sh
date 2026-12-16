#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
COMMON="--batch 512 --lr 5e-4 --epochs 15 --dim 128 --layers 4"

# confirm promising single-component arms with additional seeds (seed0 already in sweep2)
$PY train.py $COMMON --seed 1 --swiglu   --tag swiglu_d128_L4
$PY train.py $COMMON --seed 2 --swiglu   --tag swiglu_d128_L4
$PY train.py $COMMON --seed 1 --attnres  --tag attnres_d128_L4
$PY train.py $COMMON --seed 2 --attnres  --tag attnres_d128_L4
$PY train.py $COMMON --seed 1 --emb-norm --tag embnorm_d128_L4
$PY train.py $COMMON --seed 2 --emb-norm --tag embnorm_d128_L4
$PY train.py $COMMON --seed 1 --ce-weight 1.0 --tag ce1_d128_L4
$PY train.py $COMMON --seed 2 --ce-weight 1.0 --tag ce1_d128_L4

# combo of the three cheap wins
$PY train.py $COMMON --seed 0 --swiglu --attnres --emb-norm --tag combo_d128_L4
$PY train.py $COMMON --seed 1 --swiglu --attnres --emb-norm --tag combo_d128_L4
$PY train.py $COMMON --seed 2 --swiglu --attnres --emb-norm --tag combo_d128_L4

# unseen-placement OOD probe (5% placements held out, train excludes touching climbs)
$PY train.py $COMMON --seed 0 --exclude-ood --test-ood --tag ood_base
$PY train.py $COMMON --seed 0 --exclude-ood            --tag excl_base
