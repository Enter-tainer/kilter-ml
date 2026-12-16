#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
B="--dim 128 --layers 4 --batch 512 --lr 5e-4 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --decoy-dir ../data/cross/decoy/processed --grasshopper-dir ../data/cross/grasshopper/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed"
$PY mix_train.py $B --epochs 15 --seed 1 --tag mix_imgboards_novis_s1
$PY mix_train.py $B --epochs 15 --seed 2 --tag mix_imgboards_novis_s2
$PY mix_train.py $B --epochs 15 --seed 0 --moonboard-dir ../data/cross/moonboard/processed --tag mix_9boards_novis_s0
