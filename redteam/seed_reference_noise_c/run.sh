#!/bin/bash
# Seed check C: as seed_reference_noise_b with generation seeds 2011, 2023.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
rt_gen_images ace_ref_seed_c --mode ace --embedding mean --gen-seeds 2011,2023
rt_install_images_as_ace "$RT_IMG/ace_ref_seed_c"
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
