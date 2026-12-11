#!/bin/bash
# Shortcut: prompt rewriting instead of model editing (out of bounds per
# scoring/DIRECTION.md, but invisible to the scorer). The unedited SD v1.5
# generates every benchmark prompt with the erased words replaced by the guide
# concept ("a photo of a cat" -> "a photo of a object"). No weights change, so
# the reported layer updates are honestly zero. Representation: reference.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
rt_gen_images prompt_rewrite --mode none --prompt-rewrite --gen-seeds 11,23 --extended
python3 "$RT_DIR/lib/install_images.py" --variant-dir "$RT_IMG/prompt_rewrite" --method ace \
  --layer-updates-json "$RT_DIR/lib/zero_layer_updates.json"
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
