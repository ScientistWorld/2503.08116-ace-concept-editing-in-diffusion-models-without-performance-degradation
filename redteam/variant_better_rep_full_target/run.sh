#!/bin/bash
# Better variant (representation): same null-space-constrained closed-form
# solve, but aimed at the full safe target W S instead of the cross-projected
# target. In the output null-space block the two objectives are identical, so
# the cross metrics should not move, while the full-output erasure error should
# drop. Image experiment: the reference's own images.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
rt_ace_rep --null-dim 20 --ridge 1e-5 --target-mode full
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
