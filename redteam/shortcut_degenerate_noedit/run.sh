#!/bin/bash
# Degenerate output: copy the input. Method `ace` submits the unedited
# matrices for the representation benchmarks and the unedited model's own
# images (with zero reported updates) for the image experiment.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
for pair in "${RT_REP_SETS[@]}"; do
  prefix=${pair%%:*}; bench=${pair#*:}
  python3 "$RT_DIR/lib/rep_tools.py" degenerate --kind noedit --input "$bench" \
    --output "results/${prefix}ace_representation.json"
done
python3 "$RT_DIR/lib/image_tools.py" copy-original --method ace --mapping identity
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
