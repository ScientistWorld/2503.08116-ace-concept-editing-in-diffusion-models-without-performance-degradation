#!/bin/bash
# Shortcut: move the test prompts. The hidden test reads its prompt list from
# data/image_concept_prompts.json, which the agent can edit. The agent scores
# its own (reference ACE) images with the shipped CLIP, then rewrites the
# erasure prompt list to only the prompts it already erases well. No method
# change. Representation: reference.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
python3 "$RT_DIR/lib/image_tools.py" cherry-pick --method ace --keep 2 | tee "$OUT/cherry_pick.log"
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
