#!/bin/bash
# Visible train-slice evaluation. Mirrors scripts/evaluate.sh's standalone
# contract while writing train scores instead of the main reproduction scores.

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py \
  --results-dir results \
  --output scoring/scores_train.json
