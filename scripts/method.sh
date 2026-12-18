#!/bin/bash
# Run the paper's method (ACE) for both experiments.
#
# Writes the gym's submission format: edited SD v1.5 cross-attention K/V
# matrices, one safetensors file per experiment, under results/edits/ace/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

mkdir -p results/edits/ace

python method/ace_sd.py \
  --config data/concepts_core.json \
  --output results/edits/ace/sd15_object_erasure_image_core.safetensors \
  --input-null-dim 500 \
  --output-null-dim 96 \
  --t0-positions all \
  --ridge-per-prompt 10

python method/ace_sd.py \
  --config data/concepts_mass.json \
  --output results/edits/ace/sd15_mass_object_erasure.safetensors \
  --input-null-dim 500 \
  --output-null-dim 96 \
  --t0-positions all \
  --ridge-per-prompt 10
