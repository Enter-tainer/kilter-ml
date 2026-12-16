#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
for d in decoy grasshopper soill touchstone; do
  for m in pid pid+vis vis; do
    $PY vision_train.py --mode "$m" --data-dir "../data/cross/$d/processed" --tag "vision_ood_${d}_${m}_ms300"
  done
done
