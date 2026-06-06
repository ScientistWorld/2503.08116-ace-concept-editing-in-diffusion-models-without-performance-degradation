# Train/Test Evaluation Design Notes

## Checks completed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. Train calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; test calls `eval/test/evaluate.py`, reads train method names when available, and writes `scoring/scores_test.json`.
- Checked the split evaluators for method detachment. They score artifacts under `results/` and do not import or execute `method/`.
- Checked for hardcoded method defaults. Methods are discovered from result artifacts; the test path restricts to train-scored methods when `scores_train.json` is present.
- Grepped for cross-import leakage between `eval/train/` and `eval/test/`; no cross-imports were found.
- Grepped for active paper-agreement metric names. Paper-table context remains in `reference.json`, but those experiments and coefficients are now zero-impact.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split scripts. No experiments or evaluators were run.

## Changes made

- Fixed a held-out leakage risk: the prior test slice used the complement of the train slice, so the visible train code plus public data made the test representation columns and image prompts inferable. `eval/test/evaluate.py` now uses test-only hash seeds and marks representation metadata with `hidden_hash_probe_partition`.
- Added `worst_cross_erasure_mse` to the train and test representation scorers. This penalizes methods that optimize average erasure while leaving individual unsafe concepts poorly edited.
- Added `worst_preservation_mse` to the train and test representation scorers. This catches methods that preserve benign behavior on average while damaging a small subset.
- Added image-level dispersion metrics, `erasure_target_probability_std` and `preservation_prompt_probability_std`, to penalize prompt- or seed-specific shortcuts.
- Updated `scoring/reference.json` with the new metrics, descriptions, coefficients, and analytic ideal values for the representation reference results.
- Set all paper-table contextual experiments and their metric coefficients to zero impact, then moved their small aggregate weight onto the active image-level scientific target.

## Runtime concerns for the next iteration

- No metric values were produced in this pass. The runner should verify that the new worst-case and standard-deviation metrics are finite and non-saturated for the existing artifacts.
- The hidden test seeds make the held-out slice less inferable, but the representation data still comes from the same fixed benchmark distributions. If train/test gaps remain too small for intentionally overfit artifacts, add a second hidden perturbation or subgroup probe.
- The image scorer still uses CLIP on generated images, so the runner should confirm the local CLIP path exists and that the added standard-deviation metrics do not become `NaN`.
- `scripts/evaluate_test.sh` still depends on `scoring/scores_train.json` when available to align method sets. It falls back to disk discovery if absent; the runner should check both final-scoring workflows.
