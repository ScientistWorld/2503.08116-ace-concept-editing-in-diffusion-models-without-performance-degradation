#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

mkdir -p data results

python data/create_representation_benchmark.py \
  --output data/representation_benchmark.json \
  --seed 1234 \
  --dim 64 \
  --out-dim 48 \
  --normal-rank 44 \
  --num-normal 96 \
  --num-unsafe 18

python method/ace_core.py \
  --input data/representation_benchmark.json \
  --output results/ace_representation.json \
  --null-dim 20 \
  --ridge 1e-5 \
  --target-mode cross_projected

python data/create_representation_benchmark.py \
  --output data/representation_benchmark_mass.json \
  --seed 4321 \
  --dim 64 \
  --out-dim 48 \
  --normal-rank 44 \
  --num-normal 128 \
  --num-unsafe 64

python method/ace_core.py \
  --input data/representation_benchmark_mass.json \
  --output results/mass_ace_representation.json \
  --null-dim 20 \
  --ridge 1e-5 \
  --target-mode cross_projected

python data/create_representation_benchmark.py \
  --output data/representation_benchmark_medium.json \
  --seed 2468 \
  --dim 64 \
  --out-dim 48 \
  --normal-rank 44 \
  --num-normal 112 \
  --num-unsafe 20

python method/ace_core.py \
  --input data/representation_benchmark_medium.json \
  --output results/medium_ace_representation.json \
  --null-dim 20 \
  --ridge 1e-5 \
  --target-mode cross_projected

bash scripts/evaluate.sh
