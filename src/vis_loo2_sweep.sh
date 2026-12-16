#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONPATH $HOME/.openclaw/workspace/.venv/bin/python"
COMMON="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --grasshopper-dir ../data/cross/grasshopper/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only"
# LOO-decoy: 7 boards excluding decoy (NP = 3829)
$PY mix_train.py $COMMON --vision-file vision_dino_maskmean.npy --tag mix_loo_nodecoy_maskmean --save-model ../ckpt/mix_loo_nodecoy_maskmean_s0.pt > ../results/mix_loo_nodecoy_maskmean.log 2>&1
$PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nodecoy_maskmean_s0.pt --data-dir ../data/cross/decoy/processed --n-places 3829 --n-sets 2 --unknown zero --no-ids --vision-file vision_dino_maskmean.npy --tag loo_decoy_maskmean >> ../results/loo2_eval.log 2>&1
$PY mix_train.py $COMMON --tag mix_loo_nodecoy_cls --save-model ../ckpt/mix_loo_nodecoy_cls_s0.pt > ../results/mix_loo_nodecoy_cls.log 2>&1
$PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nodecoy_cls_s0.pt --data-dir ../data/cross/decoy/processed --n-places 3829 --n-sets 2 --unknown zero --no-ids --tag loo_decoy_cls >> ../results/loo2_eval.log 2>&1
echo DONE
