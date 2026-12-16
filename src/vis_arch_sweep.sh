#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONPATH $HOME/.openclaw/workspace/.venv/bin/python"
COMMON="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --decoy-dir ../data/cross/decoy/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only"
echo "=== pmean ==="
$PY mix_train.py $COMMON --vision-file vision_dino_patchmean.npy --tag mix_loo_nog_visonly_pmean --save-model ../ckpt/mix_loo_nog_visonly_pmean_s0.pt > ../results/mix_loo_nog_visonly_pmean.log 2>&1
$PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nog_visonly_pmean_s0.pt --data-dir ../data/cross/grasshopper/processed --n-places 3821 --n-sets 2 --unknown zero --no-ids --vision-file vision_dino_patchmean.npy --tag loo_grasshopper_visonly_pmean >> ../results/vis_arch_sweep_eval.log 2>&1
echo "=== p64 ==="
$PY mix_train.py $COMMON --vis-proj-dim 64 --tag mix_loo_nog_visonly_p64 --save-model ../ckpt/mix_loo_nog_visonly_p64_s0.pt > ../results/mix_loo_nog_visonly_p64.log 2>&1
$PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nog_visonly_p64_s0.pt --data-dir ../data/cross/grasshopper/processed --n-places 3821 --n-sets 2 --unknown zero --no-ids --tag loo_grasshopper_visonly_p64 >> ../results/vis_arch_sweep_eval.log 2>&1
echo DONE
