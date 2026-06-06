# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification

The reproduction is finalized at `core_claim`. The workspace demonstrates the paper's central computation on a deterministic scaled representation benchmark: ACE reaches near-zero cross-target erasure error while preserving normal representations essentially exactly on the core setting. A capacity-matched medium setting and a larger mass-edit stress setting are included, but I am not claiming a higher milestone because the full Stable Diffusion image-generation evaluation from the paper was not run. The remaining path to higher milestones is to add the original image-level CI/I2P/COCO/profession evaluations with CLIP, LPIPS, FID, nudity, and bias metrics.
