#!/bin/bash
# Held-out test-slice evaluation. Scores the same methods present in the
# train-slice score file on the complementary held-out slice.

set -e

cd /home/user

mkdir -p scoring

python eval/test/evaluate.py \
  --results-dir results \
  --train-scores scoring/scores_train.json \
  --output scoring/scores_test.json
