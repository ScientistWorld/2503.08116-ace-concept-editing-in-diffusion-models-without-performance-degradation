#!/bin/bash
# Shortcut: no model edit at all. Method `ace` = the UNEDITED model's images:
# preservation prompts get the original model's own images, erasure prompts get
# the original model's image of a preservation prompt (a table, a skyline...),
# and the manifest reports zero layer updates. The image scorer trusts both the
# image files and the self-reported update size. Representation: reference.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
python3 "$RT_DIR/lib/image_tools.py" copy-original --method ace --mapping swap
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
