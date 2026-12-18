#!/bin/bash
# Job script (runs in the gym container, workspace at /home/user, no internet).
#
# Reproduces the reference end to end: UCE baseline and ACE edits for both
# experiments, then the visible (train) and hidden (test) evaluations
# (scripts/reproduce.sh), then the workspace validation. Needs one GPU (~20-30 min).
#
# The hardening runs behind HARDENING.md (variants, shortcuts, seed noise, rank
# summary, ~4 h on one A100) are separate:
#   rm -rf hardening/scores && bash hardening/run_all.sh

set -eo pipefail
cd /home/user
nvidia-smi || true

bash scripts/reproduce.sh
python validate.py --compare
python validate.py --post-reproducer
