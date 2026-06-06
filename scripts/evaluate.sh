#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -e

cd /home/user

mkdir -p scoring

python eval/representation_metrics.py \
  --ace results/ace_representation.json \
  --uce results/uce_representation.json \
  --output scoring/scores.json

if [ -e results/image_level/manifest.json ]; then
  python eval/image_clip_metrics.py \
    --manifest results/image_level/manifest.json \
    --clip data/downloads/clip-vit-base-patch32 \
    --config data/image_concept_prompts.json \
    --output scoring/image_scores.json \
    --device cuda
  python eval/merge_scores.py scoring/scores.json scoring/image_scores.json --output scoring/scores.json
fi
