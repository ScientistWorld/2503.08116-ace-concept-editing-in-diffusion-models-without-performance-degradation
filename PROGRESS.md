# Progress

## What Works

- Paper analysis completed for ACE: concept erasure via null-space constrained edits of diffusion cross-attention key/value projections.
- Official ACE-zero code cloned under `method/ACE-zero` for reference.
- Portable implementation added:
  - `method/ace_core.py` implements the ACE null-space and cross-projection update.
  - `baseline/uce_core.py` implements the traditional closed-form UCE-style baseline.
  - `eval/representation_metrics.py` evaluates saved artifacts without importing method code.
- `python validate.py --reference-only` passes.

## Results

- CPU smoke test `bb65e294-264` generated the representation benchmark and UCE baseline artifact, then failed before ACE because `scripts/evaluate.sh` required both baseline and method outputs during the baseline-only step.

## Remaining

- Rerun `scripts/reproduce.sh` in the managed container after fixing `scripts/evaluate.sh` to score any available result artifact.
- If the scaled ACE result supports erasure with better preservation than UCE, update milestone to `core_claim`.
- If budget allows, expand from representation metrics to image generation using Stable Diffusion v1.4/v2.1.

## Issues

- Login-node Python lacks NumPy; local numerical execution was not run. Dependencies are declared in `environment/setup.sh` and will be tested in the submitted job.
- Official ACE-zero code has hard-coded author paths and stale README commands, so the runnable reproduction uses a portable implementation of the paper's equations while keeping the official code as provenance.
- Fixed after `bb65e294-264`: baseline-only scoring should be valid because `scores.json` must include methods actually run, not force every method artifact to exist.

## Deviations from Paper

- Paper setup: Stable Diffusion v1.4/v2.1 image generation with CI, I2P, COCO, professions, and Imagenette-style entity prompts. Current reproduction: scaled cross-attention representation benchmark using deterministic synthetic text-representation matrices. Reason: establish a non-trivial, runnable core-claim benchmark before downloading and running full diffusion models.
- Paper scale: 1000 concepts and projection dimensions 500/700. Current reproduction: 18 unsafe concepts, 96 normal concepts, dimension 64, null dimension 20. Reason: CPU smoke test for the exact closed-form editing computation.
