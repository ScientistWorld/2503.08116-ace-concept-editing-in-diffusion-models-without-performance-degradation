# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-05 08:40] - core_claim
- Prior CPU jobs verified a scaled ACE null-space editing benchmark through `scripts/reproduce.sh`.
- The runnable ACE path was switched to the paper's cross null-space target rather than the earlier full-target variant.

### [2026-06-05 09:15] - core_claim
- CPU job `6edc9e3c-70b` completed successfully and preserved the minimum claim on the core benchmark.
- The mass-edit setting was identified as a stress case, and explicit cross-target metrics plus a capacity-matched medium edit benchmark were added for better scoring coverage.

### [2026-06-06 21:34] - core_claim
- Final audit confirmed that `method/ace_core.py` implements ACE's projected closed-form key/value projection edit and that `eval/representation_metrics.py` evaluates saved artifacts without importing from `method/`.
- `python validate.py` and `python validate.py --compare` both pass.
- Final scored experiments in `scoring/scores.json` are `scaled_representation_core`, `scaled_medium_edit`, and `scaled_mass_edit_stress`.

### [2026-06-06 21:54] - method_runs
- Patched `eval/representation_metrics.py` to emit `branch_erasure_gap`, matching the active metric set in `scoring/reference.json`.
- Updated `scripts/run.sh` so submitted jobs regenerate the baseline and ACE artifacts through `scripts/reproduce.sh` before train/test slice evaluation.
- Fixed evaluation so benchmark inputs are loaded from tracked `data/` files instead of trusting copies embedded in method artifacts.
- Downgraded the claimed milestone from `core_claim` to `method_runs`: the current reproduction executes ACE's matrix-editing algorithm in a scaled representation setting, but it does not yet demonstrate the paper's image-level Stable Diffusion claim.
- Local execution cannot complete on the login-node Python because NumPy is only installed in the container overlay, so the fix is being submitted as a CPU test job.

### [2026-06-06 22:01] - method_runs
- Final verification confirmed that `validate.py --compare` passes for `scores.json`, `scores_train.json`, and `scores_test.json`.
- Updated `scoring/scores.json` to include the active `branch_erasure_gap` constraint metric.
- Clarified method-agnostic evaluation and scoring documents so they describe the scaled representation benchmark without presenting it as a full image-level reproduction.
- Kept the milestone at `method_runs` because the environment executes the paper's matrix-editing algorithm but does not demonstrate the full Stable Diffusion image-level core claim.

### [2026-06-06 22:32] - method_runs
- Added a minimal Stable Diffusion v1.5 image-level ACE experiment with object-erasure prompts, preservation prompts, and CLIP-based artifact evaluation.
- Downloaded the required local SD v1.5 and CLIP checkpoints into `data/downloads/` through a reproducible `scripts/download.sh`.
- Updated `scripts/reproduce.sh` to run the image experiment, merge image scores into `scoring/scores.json`, and validate the full score file.
- Submitting the GPU job that can establish whether the image-level results support `core_claim`.
