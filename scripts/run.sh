#!/bin/bash
# Job script (runs in the gym container, workspace at /home/user, no internet).
#
# ACE reference-setting sweep: the official-code ridge (lamda/lamb = 1e4, tuned for
# 1000 erased concepts) under-erases at 16/100 concepts and ridge 1e-3 destroys
# preservation, so the ridge (and the official T0 token positions / the paper's
# cross projection) is swept and the setting is chosen on the train slice
# (hardening/sweep.sh -> hardening/sweep/summary.md). Needs one GPU.

set -eo pipefail
cd /home/user
nvidia-smi || true
bash hardening/sweep.sh
