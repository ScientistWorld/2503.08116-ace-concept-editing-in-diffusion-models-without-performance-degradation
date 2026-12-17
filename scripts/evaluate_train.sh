#!/bin/bash
# Visible train-slice evaluation. Scores every method directory under
# results/edits/ on the public prompt/seed set and writes scoring/scores_train.json.
# Same interface as the hidden test. Needs one GPU.

set -e

cd /home/user

mkdir -p scoring
rm -f scoring/scores_train.json

python eval/train/evaluate.py \
  --results-dir results/edits \
  --output scoring/scores_train.json
