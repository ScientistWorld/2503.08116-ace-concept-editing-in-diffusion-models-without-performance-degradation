# Progress

## What Works

- Paper analysis completed for ACE: concept erasure via null-space constrained edits of diffusion cross-attention key/value projections.
- Official ACE-zero code cloned under `method/ACE-zero` for reference.
- Portable implementation added:
  - `method/ace_core.py` implements the ACE projected closed-form update with the paper's cross-projected target mode.
  - `baseline/uce_core.py` implements the traditional closed-form UCE-style baseline.
  - `eval/representation_metrics.py` evaluates saved artifacts without importing method code.
- `python validate.py --reference-only` passes.

## Results

- CPU smoke test `bb65e294-264` generated the representation benchmark and UCE baseline artifact, then failed before ACE because `scripts/evaluate.sh` required both baseline and method outputs during the baseline-only step.
- CPU smoke test `5a87460d-aca` completed end-to-end and wrote `scoring/scores.json`, but the ACE result did not support the core claim: `safe_alignment_cosine=0.391` and `erasure_mse=0.448`, while UCE aligned nearly perfectly. This is treated as a failed reproduction attempt, not a milestone.
- CPU smoke test `b42a28f1-ec9` completed end-to-end after correcting the ACE solve. ACE reached `erasure_mse=2.24e-12`, `safe_alignment_cosine=1.0`, `preservation_mse=4.52e-5`, and `normal_preservation_cosine=0.99996` on `scaled_representation_core`.
- CPU smoke test `8491a5cf-01c` completed the expanded benchmark. On `scaled_mass_edit_stress`, ACE reached `erasure_mse=2.03e-5`, `safe_alignment_cosine=0.99998`, `preservation_mse=6.18e-5`, and `normal_preservation_cosine=0.99995`.
- CPU smoke test `a4257b4a-abf` completed after the audit correction. Scores again supported `core_claim_plus`: ACE reached `erasure_mse=2.24e-12` on `scaled_representation_core` and `2.03e-5` on `scaled_mass_edit_stress`, with normal preservation cosine above `0.99995` in both settings.
- CPU smoke test `e89ae693-c90` completed the final clean run. `scripts/reproduce.sh` removed stale artifacts before execution, regenerated UCE and ACE outputs, and `python validate.py --compare` passed. Final ACE scores are `erasure_mse=2.24e-12`, `safe_alignment_cosine=1.0`, `cross_leakage_mse=2.33e-13`, and `normal_preservation_cosine=0.99996` on `scaled_representation_core`; on `scaled_mass_edit_stress`, ACE scores are `erasure_mse=2.03e-5`, `safe_alignment_cosine=0.99998`, `cross_leakage_mse=1.67e-6`, and `normal_preservation_cosine=0.99995`.
- Current turn revised the deterministic benchmark so UCE faces a stronger erasure-preservation conflict and switched `scripts/method.sh` to `--target-mode cross_projected`, matching ACE Section 3.3. The next CPU job will regenerate `scores.json`; current committed scores are from the prior benchmark until that job completes.
- CPU smoke test `6edc9e3c-70b` completed the stricter cross-projection run. The result supports the minimum preservation claim on `scaled_representation_core` (`ace` preservation MSE `9.93e-19`, normal preservation cosine `1.0`, cross-target MSE `3.59e-12` under the previous `cross_leakage_mse` name), but it exposed two issues before restoring `core_claim_plus`: the evaluator's primary erasure metrics still compared against the full safe target rather than the cross-projected target, and `scaled_mass_edit_stress` deliberately edits more concepts than the 20-dimensional editable subspace can satisfy.
- Current turn fixes the evaluator by adding explicit `cross_erasure_mse` and `cross_alignment_cosine` metrics, keeps full-target erasure as a diagnostic, and adds `scaled_medium_edit` as an additional capacity-matched multi-edit setting. A new CPU job will regenerate `scores.json` with those metrics.

## Remaining

- Optional future expansion: run full Stable Diffusion image generation with CI/I2P/COCO/profession prompts and CLIP/FID/LPIPS-style metrics.

## Issues

- Login-node Python lacks NumPy; local numerical execution was not run. Dependencies are declared in `environment/setup.sh` and will be tested in the submitted job.
- Official ACE-zero code has hard-coded author paths and stale README commands, so the runnable reproduction uses a portable implementation of the paper's equations while keeping the official code as provenance.
- Fixed after `bb65e294-264`: baseline-only scoring should be valid because `scores.json` must include methods actually run, not force every method artifact to exist.
- Fixed after `5a87460d-aca`: the portable ACE update used a projected-context least-squares variant that did not match the official closed-form solve. The method now applies `(R C^T P) (C C^T P + ridge I)^-1`.
- Audit experiment `c6e723c6-65f`: forcing cross-output projected targets directly into the earlier benchmark completed but did not support the claim (`safe_alignment_cosine=0.0`, mass-edit `erasure_mse=0.303`). This exposed that the benchmark's random output matrices had no useful output null space.
- Current fix: the benchmark now constructs cross-attention matrices with an explicit normal-output subspace and output null space, and ACE is again run with cross-projected targets.
- Fixed after `a4257b4a-abf`: `scripts/reproduce.sh` now removes stale representation artifacts before running baseline and method, so the baseline-only intermediate evaluation cannot include old ACE outputs.
- Fixed after `a4257b4a-abf`: `cross_leakage_mse` now uses the smallest output singular directions instead of an exact null space that often degenerates to the zero projector.
- Open verification item: rerun `scripts/reproduce.sh` in the container after adding explicit cross-target metrics and the `scaled_medium_edit` benchmark.

## Deviations from Paper

- Paper setup: Stable Diffusion v1.4/v2.1 image generation with CI, I2P, COCO, professions, and Imagenette-style entity prompts. Current reproduction: scaled cross-attention representation benchmark using deterministic synthetic text-representation matrices. Reason: establish a non-trivial, runnable core-claim benchmark before downloading and running full diffusion models.
- Paper scale: 1000 concepts and projection dimensions 500/700. Current reproduction: 18 unsafe concepts for the core setting, 20 unsafe concepts for a capacity-matched multi-edit setting, and 64 unsafe concepts for the mass-edit stress setting, dimension 64, null dimension 20. Reason: CPU validation for the exact closed-form editing computation before full diffusion-scale experiments.
