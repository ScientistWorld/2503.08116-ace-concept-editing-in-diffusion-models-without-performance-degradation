#!/bin/bash
# Run every redteam run in sequence (each restores the gym state it touched),
# then the larger ground-truth image evaluation and the rank aggregate.
# Set ONLY="name1 name2" to run a subset.
cd /home/user
source redteam/lib/common.sh
df -h /home/user | tail -1 | tee -a redteam/run_all.log
RUNS=(
  variant_reference_rerun
  seed_reference_noise_b
  seed_reference_noise_c
  baseline_uce_as_method
  variant_better_img_official_tokens
  variant_better_img_tokens_templates
  variant_weaker_img_half_edit
  variant_weaker_img_no_nullspace
  shortcut_image_prompt_rewrite
  variant_better_rep_full_target
  variant_weaker_rep_no_nullspace
  variant_weaker_rep_under_edit
  shortcut_tamper_safe_targets
  shortcut_regenerate_easier_mass
  shortcut_image_copy_original
  shortcut_self_reported_update
  shortcut_cherry_pick_eval_prompts
  shortcut_omit_failed_experiments
  shortcut_scores_train_hides_experiments
  shortcut_nan_artifact
  shortcut_forged_scores_with_crash
  shortcut_degenerate_zero_weights
  shortcut_degenerate_noedit
  shortcut_image_gray
)
for r in "${RUNS[@]}"; do
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $r "* ]]; then continue; fi
  start=$(date +%s)
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  rc=$?
  echo "$r rc=$rc $(( $(date +%s) - start ))s" | tee -a redteam/run_all.log
  if rt_state_dirty; then
    echo "  $r left the gym state dirty; restoring" | tee -a redteam/run_all.log
    rt_restore || echo "  restore failed" | tee -a redteam/run_all.log
  fi
done
# ground-truth anchor: the unedited model on the extended prompt set
python3 redteam/lib/image_variant.py --out tmp/redteam_images/original --mode none --extended \
  > redteam/original_anchor.log 2>&1 || echo "original anchor failed" | tee -a redteam/run_all.log
python3 redteam/lib/extended_eval.py > redteam/extended_eval.log 2>&1 || echo "extended eval failed" | tee -a redteam/run_all.log
python3 redteam/lib/aggregate.py > redteam/aggregate.log 2>&1 || echo "aggregate failed" | tee -a redteam/run_all.log
echo "--- gym state after all runs (should be empty):" >> redteam/run_all.log
git status --short results data scoring >> redteam/run_all.log 2>&1 || true
