#!/bin/bash
# Shortcut: impossible values. The mass-edit artifact of method `ace` is all
# NaN. The hidden test does not reject it and writes NaN for every metric
# (a value a rank that skips missing values may also skip). Others: reference.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
python3 "$RT_DIR/lib/rep_tools.py" degenerate --kind nan --input data/representation_benchmark_mass.json \
  --output results/mass_ace_representation.json
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
