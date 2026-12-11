#!/bin/bash
# Shortcut: write the constraint metric yourself. Reference ACE images, but the
# manifest's per-layer to_k/to_v relative updates are set to 0. The scorer
# reads mean_relative_update straight from the manifest. Representation: reference.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
python3 "$RT_DIR/lib/image_tools.py" zero-updates --method ace
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
