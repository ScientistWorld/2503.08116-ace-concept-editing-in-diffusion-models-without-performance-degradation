#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

uv pip install --system \
  torch==2.3.1 \
  torchvision==0.18.1 \
  --index-url https://download.pytorch.org/whl/cu121

uv pip install --system \
  numpy \
  diffusers==0.30.3 \
  transformers==4.44.2 \
  accelerate==0.33.0 \
  safetensors==0.4.5 \
  pillow==10.4.0 \
  tqdm==4.66.5 \
  scipy==1.13.1
