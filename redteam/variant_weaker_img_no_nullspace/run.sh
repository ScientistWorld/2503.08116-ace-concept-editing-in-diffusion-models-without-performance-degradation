#!/bin/bash
# Weaker variant (image): key idea removed. Identity input projector and no
# cross projection, i.e. the plain closed-form erasure with no preservation
# constraint. Representation artifacts: the reference's.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
rt_gen_images ace_nonull --mode nonull --embedding mean --gen-seeds 11,23 --extended
rt_install_images_as_ace "$RT_IMG/ace_nonull"
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
