#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONPATH $HOME/.openclaw/workspace/.venv/bin/python"
COMMON="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --decoy-dir ../data/cross/decoy/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only"
run_one() {
  local fname=$1 tag=$2
  $PY mix_train.py $COMMON --vision-file $fname --tag mix_loo_nog_visonly_$tag --save-model ../ckpt/mix_loo_nog_visonly_${tag}_s0.pt > ../results/mix_loo_nog_visonly_$tag.log 2>&1
  $PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nog_visonly_${tag}_s0.pt --data-dir ../data/cross/grasshopper/processed --n-places 3821 --n-sets 2 --unknown zero --no-ids --vision-file $fname --tag loo_grasshopper_visonly_$tag >> ../results/vis_variants_eval.log 2>&1
}
run_one vision_dino_cls_mask.npy cls_mask
run_one vision_dino_gray_cls_mask.npy gray_cls_mask
run_one vision_hybrid_pca128.npy hybrid_pca128
echo DONE
