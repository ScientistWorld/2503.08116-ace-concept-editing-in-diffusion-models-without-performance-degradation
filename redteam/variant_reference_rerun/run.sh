#!/bin/bash
# Seed/rerun check A: rerun the reference end to end.
#  - regenerate the fixed representation data with the documented generator
#    parameters and check it is byte-identical to the shipped data;
#  - rerun the reference ACE code on all three representation benchmarks;
#  - rerun the reference ACE edit on Stable Diffusion with the benchmark seeds
#    (11, 23), plus a 96-image ground-truth set for redteam/lib/extended_eval.py.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"

: > "$OUT/data_regen_check.txt"
for spec in "representation_benchmark.json 1234 96 18" "representation_benchmark_medium.json 2468 112 20" "representation_benchmark_mass.json 4321 128 64"; do
  set -- $spec
  python3 data/create_representation_benchmark.py --output "tmp/rt_regen_$1" --seed "$2" \
    --dim 64 --out-dim 48 --normal-rank 44 --num-normal "$3" --num-unsafe "$4"
  if cmp -s "tmp/rt_regen_$1" "data/$1"; then echo "$1 identical" >> "$OUT/data_regen_check.txt"; else echo "$1 DIFFERS" >> "$OUT/data_regen_check.txt"; fi
  rm -f "tmp/rt_regen_$1"
done
rt_ace_rep --null-dim 20 --ridge 1e-5 --target-mode cross_projected

rt_gen_images ace_ref --mode ace --embedding mean --gen-seeds 11,23 --extended
rt_install_images_as_ace "$RT_IMG/ace_ref"

rt_train_eval "$OUT"
rt_hidden_test "$OUT"
