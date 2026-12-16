#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONPATH $HOME/.openclaw/workspace/.venv/bin/python"
COMMON="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --decoy-dir ../data/cross/decoy/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only --vision-file vision_dino_maskmean.npy"
$PY mix_train.py $COMMON --tag mix_loo_nog_visonly_maskmean --save-model ../ckpt/mix_loo_nog_visonly_maskmean_s0.pt > ../results/mix_loo_nog_visonly_maskmean.log 2>&1
$PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nog_visonly_maskmean_s0.pt --data-dir ../data/cross/grasshopper/processed --n-places 3821 --n-sets 2 --unknown zero --no-ids --vision-file vision_dino_maskmean.npy --tag loo_grasshopper_visonly_maskmean >> ../results/vis_mask_eval.log 2>&1
$PY mix_train.py $COMMON --hold-scalar --hold-film --tag mix_loo_nog_visonly_maskmean_film --save-model ../ckpt/mix_loo_nog_visonly_maskmean_film_s0.pt > ../results/mix_loo_nog_visonly_maskmean_film.log 2>&1
$PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nog_visonly_maskmean_film_s0.pt --data-dir ../data/cross/grasshopper/processed --n-places 3821 --n-sets 2 --unknown zero --no-ids --vision-file vision_dino_maskmean.npy --tag loo_grasshopper_visonly_maskmean_film >> ../results/vis_mask_eval.log 2>&1
echo DONE
