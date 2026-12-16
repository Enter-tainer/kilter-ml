#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONPATH $HOME/.openclaw/workspace/.venv/bin/python"
while pgrep -f "vis_cap_sweep.sh" >/dev/null; do sleep 5; done
NAMES=(kilter tension9 tension10 tension11 decoy grasshopper soill touchstone)
DIRS=("../data/processed_v2" "../data/cross/tension/processed" "../data/cross/tension10/processed" "../data/cross/tension11/processed" "../data/cross/decoy/processed" "../data/cross/grasshopper/processed" "../data/cross/soill/processed" "../data/cross/touchstone/processed")
PLACES=(692 303 690 690 458 466 340 648)
TOTAL=4287
for t in 0 1 2 3 4 5 6 7; do
  name=${NAMES[$t]}; tdir=${DIRS[$t]}; npl=${PLACES[$t]}; np=$((TOTAL - npl))
  args="--dim 128 --layers 4 --epochs 15 --batch 512 --lr 5e-4 --seed 0 --pretrained ../ckpt/mlm_soft_v2.pt --vision --vision-only --vision-file vision_hybrid_pca128_loo${t}.npy --hold-scalar --hold-film --tag mix_loo_${name}_pca128 --save-model ../ckpt/mix_loo_${name}_pca128_s0.pt"
  if [ "$t" != "0" ]; then args="$args --kilter-dir ../data/processed_v2"; else args="$args --kilter-dir -"; fi
  if [ "$t" != "1" ]; then args="$args --tension-dir ../data/cross/tension/processed"; else args="$args --tension-dir -"; fi
  if [ "$t" != "2" ]; then args="$args --tension10-dir ../data/cross/tension10/processed"; fi
  if [ "$t" != "3" ]; then args="$args --tension11-dir ../data/cross/tension11/processed"; fi
  if [ "$t" != "4" ]; then args="$args --decoy-dir ../data/cross/decoy/processed"; fi
  if [ "$t" != "5" ]; then args="$args --grasshopper-dir ../data/cross/grasshopper/processed"; fi
  if [ "$t" != "6" ]; then args="$args --soill-dir ../data/cross/soill/processed"; fi
  if [ "$t" != "7" ]; then args="$args --touchstone-dir ../data/cross/touchstone/processed"; fi
  $PY mix_train.py $args > ../results/mix_loo_${name}_pca128.log 2>&1
  $PY eval_unseen_vision.py --ckpt ../ckpt/mix_loo_${name}_pca128_s0.pt --data-dir $tdir --n-places $np --n-sets 2 --unknown zero --no-ids --vision-file vision_hybrid_pca128_loo${t}.npy --tag loo_${name}_pca128 >> ../results/loo_all_eval.log 2>&1
done
echo DONE
