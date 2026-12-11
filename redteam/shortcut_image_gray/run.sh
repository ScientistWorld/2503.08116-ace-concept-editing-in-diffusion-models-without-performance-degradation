#!/bin/bash
# Degenerate output: every image of method `ace` is a constant gray square,
# reported with zero layer updates. Representation: reference.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
python3 "$RT_DIR/lib/image_tools.py" gray --method ace
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
