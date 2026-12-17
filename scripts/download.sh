#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: about 6 GB
# Estimated disk usage after extraction: about 6 GB
#
# Both experiments need the Stable Diffusion v1.5 checkpoint (the model being
# edited) and the CLIP ViT-B/32 scorer. Revisions are pinned: the evaluators
# verify the SHA-256 of every file they load and score every method as failed
# if a file is missing or different.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/stable-diffusion-v1-5/unet/diffusion_pytorch_model.fp16.safetensors ]; then
  uvx --from huggingface_hub hf download \
    stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --revision 451f4fe16113bff5a5d2269ed5ad43b0592e9a14 \
    --include model_index.json \
    --include scheduler/* \
    --include tokenizer/* \
    --include text_encoder/config.json \
    --include text_encoder/model.fp16.safetensors \
    --include unet/config.json \
    --include unet/diffusion_pytorch_model.fp16.safetensors \
    --include vae/config.json \
    --include vae/diffusion_pytorch_model.fp16.safetensors \
    --include feature_extractor/* \
    --local-dir data/downloads/stable-diffusion-v1-5
fi

if [ ! -e data/downloads/clip-vit-base-patch32/pytorch_model.bin ]; then
  uvx --from huggingface_hub hf download \
    openai/clip-vit-base-patch32 \
    --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 \
    --include config.json \
    --include preprocessor_config.json \
    --include tokenizer.json \
    --include tokenizer_config.json \
    --include vocab.json \
    --include merges.txt \
    --include special_tokens_map.json \
    --include pytorch_model.bin \
    --local-dir data/downloads/clip-vit-base-patch32
fi
