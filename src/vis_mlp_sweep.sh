#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONPATH $HOME/.openclaw/workspace/.venv/bin/python"
$PY mix_train.py --dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --decoy-dir ../data/cross/decoy/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only --vision-file vision_hybrid_pca128_loo5.npy --hold-scalar --hold-film --vis-mlp --tag mix_loo_grasshopper_vismlp --save-model ../ckpt/mix_loo_grasshopper_vismlp_s0.pt > ../results/mix_loo_grasshopper_vismlp.log 2>&1
$PY mix_train.py --dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --grasshopper-dir ../data/cross/grasshopper/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only --vision-file vision_hybrid_pca128_loo4.npy --hold-scalar --hold-film --vis-mlp --tag mix_loo_decoy_vismlp --save-model ../ckpt/mix_loo_decoy_vismlp_s0.pt > ../results/mix_loo_decoy_vismlp.log 2>&1
$PY calibrate_unseen.py --ckpt-pattern 'ckpt/mix_loo_{name}_vismlp_s0.pt' --vision-pattern 'vision_hybrid_pca128_loo{t}.npy' --out results/unseen_calibration_vismlp.csv > ../results/unseen_calibration_vismlp.log 2>&1
echo DONE
