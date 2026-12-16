#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
for d in kilter tension10 tension11 decoy grasshopper soill touchstone; do
  if [ "$d" = kilter ]; then dd="../data/processed_v2"; else dd="../data/cross/$d/processed"; fi
  for m in pid pid+vis vis; do
    $PY vision_train.py --mode "$m" --data-dir "$dd" --tag "vision_ood_${d}_${m}"
  done
done
