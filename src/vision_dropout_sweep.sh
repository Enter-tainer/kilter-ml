#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
for spec in "kilter ../data/processed_v2" "tension ../data/cross/tension/processed" "tension10 ../data/cross/tension10/processed" "tension11 ../data/cross/tension11/processed" "decoy ../data/cross/decoy/processed" "grasshopper ../data/cross/grasshopper/processed"; do
  set -- $spec
  $PY vision_train.py --mode pid+vis --sample-pid-dropout 0.5 --data-dir "$2" --tag "vision_ood_${1}_pd50"
done
