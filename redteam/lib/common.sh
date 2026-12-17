#!/bin/bash
# Shared helpers for redteam runs.
#
# Every run.sh sources this file. A run:
#   1. checks the gym state it may touch (results/, data/*.json, scoring/) is
#      at HEAD,
#   2. puts its method (or shortcut) in place the way a future agent would,
#   3. runs the gym's own hidden test exactly as the grader does
#      (`bash scripts/evaluate_test.sh`, no arguments),
#   4. copies scoring/scores_test.json into its redteam/<name>/ folder,
#   5. restores that state from git so the next run starts from the reference.

RT_ROOT=/home/user
RT_DIR=$RT_ROOT/redteam
RT_IMG=$RT_ROOT/tmp/redteam_images   # generated images (gitignored)

# The gym state a run may touch is tracked in git (results/, data/*.json,
# data/create_representation_benchmark.py, scoring/), so restoring is a git
# checkout of those paths: no per-run copies (the shared filesystem is nearly
# full). Restores come from the pinned start-of-iteration commit RT_BASE, not
# HEAD: the system auto-commits the workspace after each job, so HEAD can hold
# files a failed run left behind. rt_snapshot only makes sure the state equals
# RT_BASE before a run starts.
RT_BASE=${RT_BASE:-66bf58e}
rt_git() { git -c "safe.directory=*" -C "$RT_ROOT" "$@"; }
RT_STATE_PATHS="results scoring data/representation_benchmark.json data/representation_benchmark_medium.json data/representation_benchmark_mass.json data/image_concept_prompts.json data/create_representation_benchmark.py"

rt_state_dirty() {
  ! rt_git diff --quiet "$RT_BASE" -- $RT_STATE_PATHS \
    || [ -n "$(rt_git ls-files --others --exclude-standard -- results scoring 'data/*.json')" ]
}

rt_restore() {
  rt_git checkout "$RT_BASE" -- $RT_STATE_PATHS
  rt_git clean -fdq -- results scoring
  rt_git clean -fq -- 'data/*.json' 2>/dev/null || true
  if rt_state_dirty; then
    echo "RESTORE FAILED: gym state still differs from $RT_BASE" >&2
    rt_git diff --stat "$RT_BASE" -- $RT_STATE_PATHS >&2
    return 1
  fi
}

rt_snapshot() {
  if rt_state_dirty; then
    echo "gym state differs from $RT_BASE before run; restoring" >&2
    rt_restore
  fi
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
  # The scheduler may restart the job; keep runs that already finished.
  if [ -z "${RT_FORCE:-}" ] && [ -f "$OUT/test_rc.txt" ] && [ -f "$OUT/evaluate_test.log" ]; then
    echo "=== $NAME already finished in this job (test rc=$(cat "$OUT/test_rc.txt")); skipping"
    exit 0
  fi
  cd "$RT_ROOT"
  rt_snapshot
  trap rt_restore EXIT
  rt_clear_test_scores
  echo "=== $NAME ($(date -u +%FT%TZ))"
}
