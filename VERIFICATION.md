# Verification Report

> **Superseded (2026-12-18).** This report describes the pre-hardening gym (synthetic representation experiments, self-reported image manifests). The current benchmark, its reference and its checks are documented in `HARDENING.md`.

## Initial Assessment

The workspace entered final verification at `core_claim_plus`. The claimed
milestone was justified: the implementation contains the paper's closed-form
concept-editing computation rather than a surrogate, the image-level and scaled
representation artifacts were present, and the existing validators were passing.

I audited the workspace for problem/solution separation, reusable evaluation,
scoring incentives, download portability, train/test split consistency, and
method-agnostic documentation.

## Issues Found

- minor: The aggregate representation evaluator still exposed fixed `ace` and
  `uce` inputs, so a future method using the documented artifact format would
  not be scored automatically by `scripts/evaluate.sh`.
- minor: `scoring/TARGETS.md` described `cross_erasure_mse` as the primary
  target for two representation experiments even though `reference.json`
  actively scores `erasure_mse` as primary for those experiments.
- minor: The final verification report was stale and did not reflect the
  current image-level experiment or the latest validation job.

No critical issues were found. The strict method-agnostic files are clean, the
evaluation code does not import from `method/`, scored metrics are scientific
quantities rather than deviations from paper values, and no nonzero scored
metric depends on wall-clock runtime.

## Fixes Applied

- Generalized `eval/representation_metrics.py` to discover methods from
  `results/*_representation.json`,
  `results/medium_*_representation.json`, and
  `results/mass_*_representation.json`.
- Updated `scripts/evaluate.sh` to use the generalized representation artifact
  interface.
- Clarified `scoring/TARGETS.md` and `scoring/CONSTRAINTS.md` so future agents
  know the active targets and artifact naming contract without depending on
  paper-method internals.
- Restored `scripts/run.sh` to the full end-to-end workflow:
  `scripts/reproduce.sh`, train/test evaluation, and final validation.
- Recorded the final status in `MILESTONES.md`, `PROGRESS.md`, and
  `action.yaml`.

Validation:

- Local syntax check passed for the patched evaluator files.
- Local `python validate.py`, `python validate.py --compare`, and
  `python validate.py --post-reproducer` passed.
- CPU container job `08dd6087-32d` completed with exit code 0. It exercised the
  generalized aggregate evaluator, image scorer, train/test slice evaluators,
  `python validate.py --compare`, and `python validate.py --post-reproducer`.

## Final Judgment

The workspace is ready to serve as a research gym in both improve and
from-scratch modes. Future agents can use method-agnostic problem/evaluation
files, generate artifacts through the documented interfaces, and be scored by
evaluators that read outputs rather than rerunning this reproduction method.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled image-level and representation benchmarks only; the
  full paper benchmark suite is not reproduced.
