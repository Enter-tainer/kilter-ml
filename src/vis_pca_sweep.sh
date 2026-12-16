#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONPATH $HOME/.openclaw/workspace/.venv/bin/python"
COMMON="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --decoy-dir ../data/cross/decoy/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only"
for tag in pca64 pca256; do
  $PY mix_train.py $COMMON --vision-file vision_hybrid_${tag}.npy --tag mix_loo_nog_visonly_hybrid_${tag} --save-model ../ckpt/mix_loo_nog_visonly_hybrid_${tag}_s0.pt > ../results/mix_loo_nog_visonly_hybrid_${tag}.log 2>&1
  $PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nog_visonly_hybrid_${tag}_s0.pt --data-dir ../data/cross/grasshopper/processed --n-places 3821 --n-sets 2 --unknown zero --no-ids --vision-file vision_hybrid_${tag}.npy --tag loo_grasshopper_visonly_hybrid_${tag} >> ../results/vis_pca_eval.log 2>&1
done
COMMON2="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --grasshopper-dir ../data/cross/grasshopper/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only --vision-file vision_hybrid_pca128_nodecoy.npy"
$PY mix_train.py $COMMON2 --tag mix_loo_nodecoy_hybrid_pca128 --save-model ../ckpt/mix_loo_nodecoy_hybrid_pca128_s0.pt > ../results/mix_loo_nodecoy_hybrid_pca128.log 2>&1
$PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nodecoy_hybrid_pca128_s0.pt --data-dir ../data/cross/decoy/processed --n-places 3829 --n-sets 2 --unknown zero --no-ids --vision-file vision_hybrid_pca128_nodecoy.npy --tag loo_decoy_hybrid_pca128 >> ../results/vis_pca_eval.log 2>&1
echo DONE
