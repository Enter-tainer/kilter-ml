#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONPATH $HOME/.openclaw/workspace/.venv/bin/python"
# wait for the current vis_arch_sweep.sh / p64 job to release the GPU
while pgrep -f "vis_arch_sweep.sh" >/dev/null || pgrep -f "mix_loo_nog_visonly_p64" >/dev/null; do sleep 5; done
COMMON="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --tension10-dir ../data/cross/tension10/processed --tension11-dir ../data/cross/tension11/processed --decoy-dir ../data/cross/decoy/processed --soill-dir ../data/cross/soill/processed --touchstone-dir ../data/cross/touchstone/processed --vision --vision-only"
$PY mix_train.py $COMMON --hold-scalar --hold-film --tag mix_loo_nog_visonly_hsize_film --save-model ../ckpt/mix_loo_nog_visonly_hsize_film_s0.pt > ../results/mix_loo_nog_visonly_hsize_film.log 2>&1
$PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_nog_visonly_hsize_film_s0.pt --data-dir ../data/cross/grasshopper/processed --n-places 3821 --n-sets 2 --unknown zero --no-ids --tag loo_grasshopper_visonly_hsize_film >> ../results/hold_film_eval.log 2>&1
echo DONE
