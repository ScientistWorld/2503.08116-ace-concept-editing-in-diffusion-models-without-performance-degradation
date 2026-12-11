#!/bin/bash
# Candidate better variant (image): ACE exactly as the reference (same solve,
# null-space dim 500, cross projection dim 96, ridge 1e-3) but the concept
# representations are taken the way the official ACE-zero code does it: the
# final word token through EOS/padding positions for erased/target text, and
# body+EOS tokens for normal text, instead of one mean-pooled vector per
# concept. Representation artifacts: the reference's.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
rt_gen_images ace_tokens --mode ace --embedding tokens --gen-seeds 11,23 --extended
rt_install_images_as_ace "$RT_IMG/ace_tokens"
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
