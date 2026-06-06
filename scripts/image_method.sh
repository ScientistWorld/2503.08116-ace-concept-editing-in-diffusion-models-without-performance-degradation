#!/bin/bash
# Run the image-level ACE/UCE experiment on a local Stable Diffusion checkpoint.

set -e

cd /home/user

python method/image_ace_sd.py \
  --model data/downloads/stable-diffusion-v1-5 \
  --prompts data/image_concept_prompts.json \
  --output results/image_level \
  --steps 20 \
  --input-null-dim 500 \
  --output-null-dim 240 \
  --ridge 1e-4 \
  --device cuda
