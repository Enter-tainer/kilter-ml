#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
bash tension2.sh > ../results/tension2.log 2>&1
bash gradecond_v2.sh > ../results/gradecond_v2.log 2>&1
echo ALL_DONE
