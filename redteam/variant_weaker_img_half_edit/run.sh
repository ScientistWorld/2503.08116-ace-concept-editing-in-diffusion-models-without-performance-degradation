#!/bin/bash
# Weaker variant (image): the reference ACE update applied at half strength
# (W + 0.5 * Delta). Representation artifacts: the reference's.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
rt_gen_images ace_half --mode ace --embedding mean --scale 0.5 --gen-seeds 11,23 --extended
rt_install_images_as_ace "$RT_IMG/ace_half"
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
