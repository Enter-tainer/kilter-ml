#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONPATH $HOME/.openclaw/workspace/.venv/bin/python"
COMMON="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --decoy-dir ../data/cross/decoy/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only"
$PY mix_train.py $COMMON --vision-file vision_dino3_maskmean.npy --tag mix_loo_nog_visonly_d3mask --save-model ../ckpt/mix_loo_nog_visonly_d3mask_s0.pt > ../results/mix_loo_nog_visonly_d3mask.log 2>&1
$PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nog_visonly_d3mask_s0.pt --data-dir ../data/cross/grasshopper/processed --n-places 3821 --n-sets 2 --unknown zero --no-ids --vision-file vision_dino3_maskmean.npy --tag loo_grasshopper_visonly_d3mask >> ../results/vis_d3_eval.log 2>&1
$PY mix_train.py $COMMON --vision-file vision_dino3_cls.npy --tag mix_loo_nog_visonly_d3cls --save-model ../ckpt/mix_loo_nog_visonly_d3cls_s0.pt > ../results/mix_loo_nog_visonly_d3cls.log 2>&1
$PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nog_visonly_d3cls_s0.pt --data-dir ../data/cross/grasshopper/processed --n-places 3821 --n-sets 2 --unknown zero --no-ids --vision-file vision_dino3_cls.npy --tag loo_grasshopper_visonly_d3cls >> ../results/vis_d3_eval.log 2>&1
echo DONE
