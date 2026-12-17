#!/bin/bash
# Reproduce the reference end to end: UCE baseline and ACE edits for both
# experiments, then the visible (train) and hidden (test) evaluations.
#
# Assumes the container is built and scripts/download.sh has been run.
# Needs one GPU (about 20 minutes on an H100).

set -e

cd /home/user

rm -rf results/edits
bash scripts/baseline.sh uce
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_train.json scoring/scores.json
