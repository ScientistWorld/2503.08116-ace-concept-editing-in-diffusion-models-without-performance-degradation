# Reproduction Milestones

**Current: core_claim_plus**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-05 08:15] - none
- Read the ACE paper and identified the core closed-form cross-attention editing algorithm.
- Cloned the official ACE-zero repository into `method/ACE-zero` for provenance.
- Implemented a portable scaled representation benchmark, ACE method, UCE baseline, and method-agnostic evaluator.
- Structural validation passes with `python validate.py --reference-only`.

### [2026-06-05 08:35] - none
- CPU smoke job `bb65e294-264` reached benchmark generation and UCE baseline execution.
- The job failed because the evaluator required ACE output while running the baseline-only step; evaluation now accepts any completed result artifact.

### [2026-06-05 08:55] - none
- CPU smoke job `5a87460d-aca` completed end-to-end and produced `scoring/scores.json`.
- ACE did not support the core claim on that run (`erasure_mse=0.448`, `safe_alignment_cosine=0.391`), so no milestone above `none` is claimed.
- Replaced the portable ACE update with the official projected closed-form solve and prepared a rerun.

### [2026-06-05 09:05] - core_claim
- CPU smoke job `b42a28f1-ec9` completed end-to-end after the ACE solve correction.
- ACE achieved near-perfect unsafe-to-safe alignment and near-perfect normal preservation on `scaled_representation_core`.
- Added a second mass-edit stress experiment and prepared a CPU rerun to test an additional setting.

### [2026-06-05 09:20] - core_claim_plus
- CPU smoke job `8491a5cf-01c` completed the expanded benchmark.
- ACE achieved near-perfect unsafe-to-safe alignment and normal preservation on both `scaled_representation_core` and `scaled_mass_edit_stress`.
- `scripts/reproduce.sh`, `scripts/evaluate.sh`, and `scoring/scores.json` now cover both scaled experiments.

## Stop Justification
- Stopping at `core_claim_plus`: the actual ACE projected closed-form algorithm runs end-to-end and supports the core claim on two scaled representation settings. Full diffusion image reproduction remains a documented optional expansion.
