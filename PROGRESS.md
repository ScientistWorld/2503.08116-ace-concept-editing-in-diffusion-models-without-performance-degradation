# Progress

## Final Status

Current milestone: `core_claim`.

The workspace contains a runnable scaled reproduction of ACE's core algorithm:
null-space constrained closed-form editing of diffusion-style cross-attention
key/value projection matrices. The final environment validates successfully
with `python validate.py` and `python validate.py --compare`.

## What Works

- Paper analysis completed for ACE: concept erasure through null-space
  constrained updates to cross-attention projections.
- Official ACE-zero code is preserved under `method/ACE-zero` as provenance.
- Portable runnable implementation:
  - `method/ace_core.py` implements the projected ACE closed-form update with
    cross-projected targets.
  - `baseline/uce_core.py` implements a UCE-style closed-form baseline.
  - `data/create_representation_benchmark.py` generates deterministic scaled
    representation benchmarks.
  - `eval/representation_metrics.py` scores saved artifacts without importing
    from `method/`.
- `scripts/reproduce.sh` clears stale representation artifacts, runs the
  baseline and ACE method, evaluates them, and validates the score files.

## Results Achieved

Final `scoring/scores.json` contains three scored experiments:

- `scaled_representation_core`: ACE reaches `cross_erasure_mse=3.59e-12`,
  `cross_alignment_cosine=1.0`, `preservation_mse=9.93e-19`, and
  `normal_preservation_cosine=1.0`. This supports the core claim in the scaled
  representation setting.
- `scaled_medium_edit`: ACE reaches `cross_erasure_mse=1.15e-9`,
  `cross_alignment_cosine=1.0`, `preservation_mse=1.24e-17`, and
  `normal_preservation_cosine=1.0` on a capacity-matched multi-edit setting.
- `scaled_mass_edit_stress`: ACE reaches `cross_erasure_mse=1.81e-4`,
  `cross_alignment_cosine=0.992`, `preservation_mse=5.51e-19`, and
  `normal_preservation_cosine=1.0` under a heavier edit load.

The UCE baseline is included in every scored experiment. It often matches the
cross-target erasure metric but shows weaker preservation in the mass-edit
stress setting (`preservation_mse=0.0257`, `normal_preservation_cosine=0.982`),
which makes the erasure-preservation trade-off measurable.

## Issues Encountered

- An early baseline-only run failed because evaluation initially required both
  baseline and method artifacts. The evaluator now scores whichever expected
  artifacts exist.
- An early ACE implementation used an incorrect projected least-squares variant.
  It was fixed to the closed-form update `(R C^T P) (C C^T P + ridge I)^-1`.
- A random-output benchmark made cross-projected targets degenerate. The data
  generator now creates an explicit normal-output subspace and output null
  subspace.
- The login-node Python environment does not have NumPy installed, so numerical
  reproduction is expected to run inside the configured container. Dependencies
  are declared in `environment/setup.sh`, and the scored artifacts were produced
  by prior CPU jobs.

## Remaining Work

To move beyond `core_claim`, the next step is a full Stable Diffusion
image-generation reproduction using the paper's CI, I2P, COCO, profession, and
entity-retention prompt sets with CLIP, LPIPS, FID, nudity, and bias metrics.
The current scaled benchmark is useful for the core matrix-editing computation
but does not reproduce the paper's full image-level tables.

## Deviations from Paper

- Paper setup: Stable Diffusion v1.4/v2.1 image generation evaluated on
  CI/I2P/COCO/profession/entity prompt sets. Current setup: deterministic
  scaled cross-attention representation benchmarks.
- Paper scale: up to 1000 edited concepts and projection dimensions 500/700.
  Current setup: dimension 64, output dimension 48, null dimension 20, with
  18 unsafe concepts for the core setting, 20 for the medium setting, and 64
  for the stress setting.
- Reason for deviation: the scaled benchmark keeps the paper's computational
  edit procedure intact while providing a small, reusable environment that can
  run within the available CPU validation path.
