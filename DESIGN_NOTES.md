# Train/Test Evaluation Design Notes

## Checks completed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py`, reads the train score method list when present, and writes `scoring/scores_test.json`.
- Checked both split evaluators for method detachment. They read method-produced JSON artifacts from `results/` and do not import or execute `method/`.
- Checked for hardcoded method defaults. The split evaluators discover method artifacts from disk; the test evaluator can restrict to methods already scored on train.
- Checked for train/test cross-import leakage. There are no imports between `eval/train/` and `eval/test/`.
- Checked `scoring/reference.json` for required metric fields and paper-agreement metric names. Active train/test metrics now all include `higher_is_better`, `coefficient`, and `description`, and none are paper-agreement metrics.
- Ran `bash -n` on both split scripts and a static metric-coverage check against active `reference.json` experiments.

## Changes made

- Replaced the duplicate `cross_leakage_mse` train/test metric with `branch_erasure_gap`.
- `branch_erasure_gap` measures the absolute difference between key-side and value-side cross-erasure MSE. This sharpens the split against a shortcut that optimizes the average by satisfying only one attention branch.
- Kept `cross_leakage_mse` as a zero-coefficient legacy compatibility metric because the existing root `scoring/scores.json` still contains that key. It is emitted by both split evaluators but does not affect scoring.
- Added descriptions to every metric entry in `scoring/reference.json`.
- Kept the paper-table context experiments at tiny positive weights required by validation. Paper-reported wall-clock duration metrics have zero coefficient because hardware-dependent timing is not a reliable ResearchGym score.
- Removed generated `eval/__pycache__/` artifacts.

## Runtime concerns for the next iteration

- No experiments were run in this design pass. The runner should confirm that `branch_erasure_gap` has non-saturated values on at least one nontrivial method and that it does not dominate the aggregate score.
- The held-out split partitions representation columns from the same generated artifacts. This is appropriate for detecting train-column overfit, but it is not a full domain shift. If a future runner observes nearly identical train/test scores for intentionally overfit artifacts, add a second held-out perturbation or subgroup split.
- `scripts/evaluate_test.sh` expects `scoring/scores_train.json` when available, but falls back to disk discovery if it is absent. The runner should verify both paths remain usable for final scoring workflows.
- `cross_leakage_mse` remains a legacy zero-coefficient metric. The active leakage/balance check added in this pass is `branch_erasure_gap`.
