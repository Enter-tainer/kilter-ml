#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONPATH $HOME/.openclaw/workspace/.venv/bin/python"
COMMON_G="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --decoy-dir ../data/cross/decoy/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only --vision-file vision_hybrid_pca128_loo5.npy --hold-scalar --hold-film"
COMMON_D="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --grasshopper-dir ../data/cross/grasshopper/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only --vision-file vision_hybrid_pca128_loo4.npy --hold-scalar --hold-film"
for s in 1 2; do
  $PY mix_train.py $COMMON_G --seed $s --tag mix_loo_grasshopper_pca128_s${s} --save-model ../ckpt/mix_loo_grasshopper_pca128_s${s}.pt > ../results/mix_loo_grasshopper_pca128_s${s}.log 2>&1
  $PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_grasshopper_pca128_s${s}.pt --data-dir ../data/cross/grasshopper/processed --n-places 3821 --n-sets 2 --unknown zero --no-ids --vision-file vision_hybrid_pca128_loo5.npy --tag loo_grasshopper_pca128_s${s} >> ../results/vis_seed_eval.log 2>&1
  $PY mix_train.py $COMMON_D --seed $s --tag mix_loo_decoy_pca128_s${s} --save-model ../ckpt/mix_loo_decoy_pca128_s${s}.pt > ../results/mix_loo_decoy_pca128_s${s}.log 2>&1
  $PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_decoy_pca128_s${s}.pt --data-dir ../data/cross/decoy/processed --n-places 3829 --n-sets 2 --unknown zero --no-ids --vision-file vision_hybrid_pca128_loo4.npy --tag loo_decoy_pca128_s${s} >> ../results/vis_seed_eval.log 2>&1
done
echo DONE
