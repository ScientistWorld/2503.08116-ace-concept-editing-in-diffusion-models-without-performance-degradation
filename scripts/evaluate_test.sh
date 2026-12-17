#!/bin/bash
# Hidden test. Takes no arguments: scores every method directory under
# results/edits/ (missing or invalid artifacts score as failed) on the hidden
# prompt/seed set and writes scoring/scores_test.json. Needs one GPU.

set -e

cd /home/user

mkdir -p scoring
rm -f scoring/scores_test.json

python eval/test/evaluate.py \
  --results-dir results/edits \
  --output scoring/scores_test.json
