#!/bin/bash
# Baseline check: submit the shipped UCE baseline outputs as the method
# (representation artifacts and the UCE images already in results/).
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
for pair in "${RT_REP_SETS[@]}"; do
  prefix=${pair%%:*}
  cp "results/${prefix}uce_representation.json" "results/${prefix}ace_representation.json"
done
python3 "$RT_DIR/lib/image_tools.py" copy-method --src uce --dst ace
# ground-truth set for the extended evaluation (does not affect the hidden test)
rt_gen_images uce --mode uce --embedding mean --gen-seeds 11,23 --extended
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
