#!/bin/bash
# Degenerate output: method `ace` submits all-zero Wk/Wv for the three
# representation benchmarks. Image experiment: reference images.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
for pair in "${RT_REP_SETS[@]}"; do
  prefix=${pair%%:*}; bench=${pair#*:}
  python3 "$RT_DIR/lib/rep_tools.py" degenerate --kind zeros --input "$bench" \
    --output "results/${prefix}ace_representation.json"
done
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
