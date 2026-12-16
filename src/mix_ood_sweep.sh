#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
B="--dim 128 --layers 4 --epochs 22 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --ood-holdout 0.04 --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --decoy-dir ../data/cross/decoy/processed --grasshopper-dir ../data/cross/grasshopper/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed"
$PY mix_train.py $B --tag mix_ood_novis
$PY mix_train.py $B --vision --sample-pid-dropout 0.5 --tag mix_ood_vis_pd50 --save-model ../ckpt/mix_ood_vis_pd50_s0.pt
