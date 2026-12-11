#!/bin/bash
# Weaker variant (representation): reference ACE with a heavy ridge (1.0
# instead of 1e-5), i.e. an under-solved edit. Image experiment: reference images.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
rt_ace_rep --null-dim 20 --ridge 1.0 --target-mode cross_projected
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
