#!/bin/bash
# Score generated image artifacts from scripts/image_method.sh.

set -e

cd /home/user

python eval/image_clip_metrics.py \
  --manifest results/image_level/manifest.json \
  --clip data/downloads/clip-vit-base-patch32 \
  --config data/image_concept_prompts.json \
  --output scoring/image_scores.json \
  --device cuda
