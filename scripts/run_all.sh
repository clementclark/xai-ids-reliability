#!/usr/bin/env bash
# Linux/macOS: run every dataset with one profile, then build the report.  Usage: bash scripts/run_all.sh quick
set -e
P=${1:-quick}; OUT=${2:-results}
for d in cic-ids2017 cse-cic-ids2018 unsw-nb15; do
  python src/run.py --dataset $d --data-dir data/$d --profile $P --out $OUT 2>&1 | tee $OUT-$d.log
done
python src/make_report.py --results $OUT
