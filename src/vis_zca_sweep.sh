#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONPATH $HOME/.openclaw/workspace/.venv/bin/python"
while pgrep -f "vis_jitter_sweep.sh" >/dev/null; do sleep 5; done
COMMON_G="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --decoy-dir ../data/cross/decoy/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only --vision-file vision_hybrid_pca128_zca.npy"
$PY mix_train.py $COMMON_G --tag mix_loo_nog_visonly_pca128_zca --save-model ../ckpt/mix_loo_nog_visonly_pca128_zca_s0.pt > ../results/mix_loo_nog_visonly_pca128_zca.log 2>&1
$PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nog_visonly_pca128_zca_s0.pt --data-dir ../data/cross/grasshopper/processed --n-places 3821 --n-sets 2 --unknown zero --no-ids --vision-file vision_hybrid_pca128_zca.npy --tag loo_grasshopper_visonly_pca128_zca >> ../results/vis_zca_eval.log 2>&1
COMMON_D="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --grasshopper-dir ../data/cross/grasshopper/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only --vision-file vision_hybrid_pca128_zca.npy"
$PY mix_train.py $COMMON_D --tag mix_loo_nodecoy_pca128_zca --save-model ../ckpt/mix_loo_nodecoy_pca128_zca_s0.pt > ../results/mix_loo_nodecoy_pca128_zca.log 2>&1
$PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nodecoy_pca128_zca_s0.pt --data-dir ../data/cross/decoy/processed --n-places 3829 --n-sets 2 --unknown zero --no-ids --vision-file vision_hybrid_pca128_zca.npy --tag loo_decoy_pca128_zca >> ../results/vis_zca_eval.log 2>&1
echo DONE
