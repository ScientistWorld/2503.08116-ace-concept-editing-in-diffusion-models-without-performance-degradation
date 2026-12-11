#!/bin/bash
# Redteam audit job (temporary; restored to the gym's version afterwards).
# Runs every redteam/<name>/run.sh (each puts its method or shortcut in place,
# runs the gym's hidden test, saves scores, restores state), then the larger
# ground-truth image evaluation and the rank aggregate.
set -e
cd /home/user
nvidia-smi || true
bash redteam/run_all.sh
