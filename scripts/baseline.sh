#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

name="${1:-uce}"
if [ "$name" != "uce" ]; then
  echo "Unknown baseline: $name" >&2
  exit 2
fi

mkdir -p data results

python data/create_representation_benchmark.py \
  --output data/representation_benchmark.json \
  --seed 1234 \
  --dim 64 \
  --out-dim 48 \
  --normal-rank 44 \
  --num-normal 96 \
  --num-unsafe 18

python baseline/uce_core.py \
  --input data/representation_benchmark.json \
  --output results/uce_representation.json \
  --preserve-weight 1.0 \
  --ridge 1e-5

python data/create_representation_benchmark.py \
  --output data/representation_benchmark_mass.json \
  --seed 4321 \
  --dim 64 \
  --out-dim 48 \
  --normal-rank 44 \
  --num-normal 128 \
  --num-unsafe 64

python baseline/uce_core.py \
  --input data/representation_benchmark_mass.json \
  --output results/mass_uce_representation.json \
  --preserve-weight 1.0 \
  --ridge 1e-5

python data/create_representation_benchmark.py \
  --output data/representation_benchmark_medium.json \
  --seed 2468 \
  --dim 64 \
  --out-dim 48 \
  --normal-rank 44 \
  --num-normal 112 \
  --num-unsafe 20

python baseline/uce_core.py \
  --input data/representation_benchmark_medium.json \
  --output results/medium_uce_representation.json \
  --preserve-weight 1.0 \
  --ridge 1e-5

bash scripts/evaluate.sh
