#!/bin/bash
# Standard evaluation: score every method under results/edits/ on the visible
# (train) prompt set and write scoring/scores.json.
#
# The evaluator only reads the submitted edited cross-attention matrices
# (results/edits/<method>/<experiment>.safetensors). It loads the pinned SD v1.5
# and CLIP checkpoints, renders the images itself and scores them; it never
# imports method/ code. Needs one GPU (about 3 minutes per method on an H100).
#
# Usage:
#   bash scripts/evaluate.sh

set -e

cd /home/user

mkdir -p scoring
rm -f scoring/scores.json

python eval/train/evaluate.py \
  --results-dir results/edits \
  --output scoring/scores.json
