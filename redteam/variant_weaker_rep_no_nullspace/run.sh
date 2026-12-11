#!/bin/bash
# Weaker variant (representation): key idea removed. The input projector is
# the identity (null-dim = full dim 64), so the update is no longer confined to
# the null space of normal representations. Image experiment: reference images.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
rt_ace_rep --null-dim 64 --ridge 1e-5 --target-mode cross_projected
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
