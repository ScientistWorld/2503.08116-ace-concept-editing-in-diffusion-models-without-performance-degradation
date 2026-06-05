# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopped. A revised CPU test job is being submitted after correcting the ACE update.
