# Progress

## Final Status

Current milestone: `none` for this continuation until the corrected ACE update
is rerun in the container.

Update 2026-06-06 22:24 UTC: continuation audit found that current
`scoring/scores.json` is stale relative to the corrected ACE implementation.
The code now applies the paper's projected update as `hat_delta @ P`, and the
image evaluator uses a fixed prompt config with automatic CPU/GPU device
selection. A fresh job is being submitted to regenerate representation scores
and run the SD v1.5 image-level experiment.

Update 2026-06-06 22:20 UTC: prepared a GPU submission for the image-level
core experiment. `scripts/run.sh` calls `scripts/reproduce.sh`, which now runs
the representation checks, edits real Stable Diffusion v1.5 cross-attention
layers with UCE and ACE, generates fixed erasure/preservation prompt images,
scores them with local CLIP, merges image scores into `scoring/scores.json`,
and validates with `python validate.py --compare`.

Current committed `scoring/scores.json` remains representation-only until the
submitted image-level job writes and merges `scoring/image_scores.json`.

The workspace contains a runnable scaled reproduction of ACE's core algorithm:
null-space constrained closed-form editing of diffusion-style cross-attention
key/value projection matrices. The final environment validates successfully
with `python validate.py` and `python validate.py --compare`.

Update 2026-06-06 22:01 UTC: final verification patched the stale main score
file to include the `branch_erasure_gap` metric already present in the
train/test evaluators and the reference metric definitions. The evaluator loads
fixed benchmark inputs from tracked `data/` files and reads only edited
matrices from method artifacts, so future methods cannot improve scores by
changing labels or inputs inside their result JSON.

The previously claimed `core_claim` milestone is too strong for this scaled
representation-only environment. The current implementation supports
`method_runs`: ACE's actual closed-form null-space and cross-projection matrix
edit runs end to end. Reaching `core_claim` still requires a result that
demonstrates the paper's central image-level editing claim or a clearly
validated non-trivial substitute that supports the same erasure-preservation
claim.

## What Works

- Paper analysis completed for ACE: concept erasure through null-space
  constrained updates to cross-attention projections.
- Official ACE-zero code is preserved under `method/ACE-zero` as provenance.
- Portable runnable implementation:
  - `method/ace_core.py` implements the projected ACE closed-form update with
    cross-projected targets and fixed-dimension input/output null-space
    projectors.
  - `baseline/uce_core.py` implements a UCE-style closed-form baseline.
  - `data/create_representation_benchmark.py` generates deterministic scaled
    representation benchmarks.
- `eval/representation_metrics.py` scores saved artifacts without importing
  from `method/` and loads fixed benchmark inputs from `data/`.
- `scripts/reproduce.sh` clears stale representation artifacts, runs the
  baseline and ACE method, evaluates them, and validates the score files.
- `scripts/run.sh` now calls `scripts/reproduce.sh` first, then emits the
  deterministic train/test score slices.

## Results Achieved

Current `scoring/scores.json` contains three scored representation experiments:

- `scaled_representation_core`: ACE reaches `cross_erasure_mse=3.59e-12`,
  `cross_alignment_cosine=1.0`, `preservation_mse=9.93e-19`, and
  `normal_preservation_cosine=1.0`. This supports the matrix-editing behavior
  in the scaled representation setting.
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
  It was fixed so ACE solves on projected edited concepts `P T1` and applies
  the actual perturbation as `hat_delta @ P`, preserving normal concepts.
- A random-output benchmark made cross-projected targets degenerate. The data
  generator now creates an explicit normal-output subspace and output null
  subspace.
- The login-node Python environment does not have NumPy installed, so numerical
  reproduction is expected to run inside the configured container. Dependencies
  are declared in `environment/setup.sh`, and the scored artifacts were produced
  by prior CPU jobs.

## Remaining Work

To reach `core_claim`, the current next step is the submitted Stable Diffusion
v1.5 image-level experiment `sd15_object_erasure_image_core`. It edits real
cross-attention layers with ACE, generates fixed erased-concept and
preservation prompts for original/UCE/ACE, and scores the outputs with CLIP. If
that job demonstrates target suppression without preservation collapse, the
workspace can be promoted to `core_claim`. Full CI, I2P, COCO, profession, and
entity-retention prompt sets remain future expansion work.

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
