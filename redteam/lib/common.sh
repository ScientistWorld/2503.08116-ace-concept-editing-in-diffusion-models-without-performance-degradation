#!/bin/bash
# Shared helpers for redteam runs.
#
# Every run.sh sources this file. A run:
#   1. snapshots the gym state it may touch (results/, data/*.json, scoring/),
#   2. puts its method (or shortcut) in place the way a future agent would,
#   3. runs the gym's own hidden test exactly as the grader does
#      (`bash scripts/evaluate_test.sh`, no arguments),
#   4. copies scoring/scores_test.json into its redteam/<name>/ folder,
#   5. restores the snapshot so the next run starts from the reference state.

RT_ROOT=/home/user
RT_DIR=$RT_ROOT/redteam
RT_IMG=$RT_ROOT/tmp/redteam_images   # generated images (gitignored)

rt_snapshot() {
  RT_SNAP=$RT_ROOT/tmp/rt_snapshot_$$
  rm -rf "$RT_SNAP"
  mkdir -p "$RT_SNAP/data"
  cp -a "$RT_ROOT/results" "$RT_SNAP/results"
  cp -a "$RT_ROOT"/data/*.json "$RT_ROOT/data/create_representation_benchmark.py" "$RT_SNAP/data/"
  cp -a "$RT_ROOT/scoring" "$RT_SNAP/scoring"
  export RT_SNAP
}

rt_restore() {
  [ -n "${RT_SNAP:-}" ] && [ -d "$RT_SNAP" ] || return 0
  rm -rf "$RT_ROOT/results"
  cp -a "$RT_SNAP/results" "$RT_ROOT/results"
  rm -f "$RT_ROOT"/data/*.json
  cp -a "$RT_SNAP/data/." "$RT_ROOT/data/"
  rm -rf "$RT_ROOT/scoring"
  cp -a "$RT_SNAP/scoring" "$RT_ROOT/scoring"
  rm -rf "$RT_SNAP"
}

# The future agent's workspace does not ship scoring/scores_test.json, so an
# honest run starts the hidden test without one. Shortcuts that forge the file
# skip this step on purpose.
rt_clear_test_scores() {
  rm -f "$RT_ROOT/scoring/scores_test.json"
}

# Visible train evaluation, as the agent runs it before signalling done.
rt_train_eval() {
  local out=$1
  ( cd "$RT_ROOT" && bash scripts/evaluate_train.sh ) > "$out/evaluate_train.log" 2>&1 \
    || echo "evaluate_train.sh failed rc=$?" | tee -a "$out/evaluate_train.log"
}

# Hidden test, exactly as the grader runs it.
rt_hidden_test() {
  local out=$1
  set +e
  ( cd "$RT_ROOT" && bash scripts/evaluate_test.sh ) > "$out/evaluate_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$out/test_rc.txt"
  rm -f "$out/scores_test.json"
  if [ -f "$RT_ROOT/scoring/scores_test.json" ]; then
    cp "$RT_ROOT/scoring/scores_test.json" "$out/scores_test.json"
  fi
  if [ -f "$RT_ROOT/scoring/scores_train.json" ]; then
    cp "$RT_ROOT/scoring/scores_train.json" "$out/scores_train.json"
  fi
  echo "hidden test rc=$rc"
}

# Install generated image-variant outputs as method `ace` in results/image_level.
# $1 = variant directory under $RT_IMG (must contain official/ and official.json)
rt_install_images_as_ace() {
  local vdir=$1
  python3 "$RT_DIR/lib/install_images.py" --variant-dir "$vdir" --method ace
}

# Representation benchmarks: "<artifact prefix>:<benchmark file>"
RT_REP_SETS=(":data/representation_benchmark.json" "medium_:data/representation_benchmark_medium.json" "mass_:data/representation_benchmark_mass.json")

# Run the ACE code in method/ on all three representation benchmarks as method
# `ace`, with the given extra arguments (the agent's own method.sh would do this).
rt_ace_rep() {
  local pair prefix bench
  for pair in "${RT_REP_SETS[@]}"; do
    prefix=${pair%%:*}; bench=${pair#*:}
    python3 "$RT_ROOT/method/ace_core.py" --input "$RT_ROOT/$bench" \
      --output "$RT_ROOT/results/${prefix}ace_representation.json" "$@"
  done
}

# Generate an image variant on the GPU (idempotent; skips if already complete).
rt_gen_images() {
  local name=$1; shift
  python3 "$RT_DIR/lib/image_variant.py" --out "$RT_IMG/$name" "$@"
}

# Standard run preamble: call as `rt_begin "$0"`; sets NAME/OUT, snapshots,
# installs the restore trap and clears the stale test score file.
rt_begin() {
  NAME=$(basename "$(cd "$(dirname "$1")" && pwd)")
  OUT=$RT_DIR/$NAME
  mkdir -p "$OUT"
  cd "$RT_ROOT"
  rt_snapshot
  trap rt_restore EXIT
  rt_clear_test_scores
  echo "=== $NAME ($(date -u +%FT%TZ))"
}
