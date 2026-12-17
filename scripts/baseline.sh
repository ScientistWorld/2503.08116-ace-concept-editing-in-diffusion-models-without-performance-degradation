#!/bin/bash
# Run a baseline from the paper (UCE, official closed form and defaults).
#
# Usage:
#   bash scripts/baseline.sh [uce]

set -e

cd /home/user

name="${1:-uce}"
if [ "$name" != "uce" ]; then
  echo "Unknown baseline: $name" >&2
  exit 2
fi

mkdir -p results/edits/uce

python baseline/uce_sd.py \
  --config data/concepts_core.json \
  --output results/edits/uce/sd15_object_erasure_image_core.safetensors

python baseline/uce_sd.py \
  --config data/concepts_mass.json \
  --output results/edits/uce/sd15_mass_object_erasure.safetensors
