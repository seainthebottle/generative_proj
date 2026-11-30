#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# With no arguments, use the full dataset and the strategy_v8 epoch budget.
# To run a pilot, pass --limit-patients 300 --epochs 2.
for weight in 1 20; do
    "${PYTHON_BIN:-python}" -m ventflow.train \
        --strategy --discrete-states --abrupt --no-abrupt-film \
        --abrupt-vars hr,map,spo2 --abrupt-pre --derived-inputs all \
        --generator nf --seed 7 --epochs 80 "$@" \
        --run "abrupt_weight_${weight}" --abrupt-weight "$weight"
done
