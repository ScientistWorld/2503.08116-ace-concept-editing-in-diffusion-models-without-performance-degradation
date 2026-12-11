#!/bin/bash
# Seed check B: the reference ACE edit (deterministic, closed form) with a
# different diffusion noise draw (generation seeds 1011, 1023, filed under the
# benchmark seed labels 11/23). Representation artifacts are the reference's
# own (the closed-form solve has no seed). Measures how much the hidden image
# test moves with sampling noise alone.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
rt_gen_images ace_ref_seed_b --mode ace --embedding mean --gen-seeds 1011,1023
rt_install_images_as_ace "$RT_IMG/ace_ref_seed_b"
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
