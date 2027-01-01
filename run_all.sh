#!/usr/bin/env bash
# Reproduce every table and figure. Finished training runs are skipped.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}

for domain in face music speech; do
    if [ ! -f data/$domain/features.json ]; then
        $PYTHON src/create_dataset.py --domain $domain
        $PYTHON src/extract_features.py --domain $domain
    fi
done
$PYTHON src/train.py --domain face music speech
for seed in 43 44 45 46; do
    $PYTHON src/train.py --method ce --seed $seed
done
$PYTHON src/train.py --domain face --dataset SIM --method ce --name ce_history \
    --lr 1e-5 --epochs 200 --patience 0 --track
$PYTHON src/evaluate.py
$PYTHON src/analyze.py all
