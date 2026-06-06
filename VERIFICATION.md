# Verification Report

## Initial Assessment

The workspace contained a runnable scaled representation-space reproduction of
ACE's matrix-editing computation, with prior logs claiming `core_claim` before a
later downgrade to `method_runs`. The downgrade is justified: the implementation
runs the paper's core matrix update, but the scored environment does not
evaluate Stable Diffusion image generation, unsafe-image rates, CLIP/LPIPS/FID,
or the paper's other image-level claims.

## Issues Found

- critical: The claimed `core_claim` milestone was not supported by the
  available experiments; this workspace validates a scaled representation task,
  not the paper's full image-level erasure-preservation claim.
- minor: `scoring/scores.json` was stale and missing the active
  `branch_erasure_gap` constraint metric already present in `reference.json`,
  `scores_train.json`, and `scores_test.json`.
- minor: Method-agnostic documentation over-specified artifact fields and could
  imply that future submissions should provide benchmark inputs in result
  artifacts.
- minor: The scaled `reference.json` rows needed explicit notes explaining that
  their reference values are analytic gym targets, not paper-reported table
  values.

## Fixes Applied

- Kept `MILESTONES.md` at `method_runs` and updated the stop justification.
- Added `branch_erasure_gap` values to the main `scoring/scores.json` for all
  scored methods and experiments, then ran `python validate.py --compare`
  successfully.
- Clarified `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, and
  `scoring/CONSTRAINTS.md` so from-scratch agents see a method-agnostic problem
  and a clean artifact interface.
- Added explanatory `notes` fields to the scaled representation experiments in
  `scoring/reference.json`.

## Final Judgment

This workspace is ready as a partial research gym for the scaled representation
editing benchmark. It is not ready to be advertised as a `core_claim`
reproduction of the full paper because the image-level protocol remains
unimplemented.

- Milestone: method_runs
- Ready for gym use: partial
- Confidence: medium
- Key limitation: scaled representation-space benchmark only, with no full
  Stable Diffusion image-level evaluation.
