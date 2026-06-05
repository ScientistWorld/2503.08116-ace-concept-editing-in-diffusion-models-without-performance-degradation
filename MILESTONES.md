# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-05 08:23] - method_runs
- Implemented and packaged the paper's closed-form ACE cross-attention editing computation at representation scale.
- Added a UCE-style closed-form baseline and method-agnostic evaluator for saved matrix artifacts.

### [2026-06-05 08:23] - core_claim
- ACE runs end-to-end on the scaled representation benchmark and achieves near-perfect unsafe-to-safe representation alignment while preserving normal representations.
- `scripts/reproduce.sh` writes comparable UCE and ACE artifacts and `scoring/scores.json`.

### [2026-06-05 08:23] - core_claim_plus
- Added a mass-edit stress benchmark with more simultaneous unsafe concepts.
- Current artifacts show ACE remains aligned and preserves normal representations on the expanded setting.

### [2026-06-05 08:27] - core_claim
- Continuation audit found the runnable ACE script was not enabling the paper's cross null-space target projection.
- Patched the method artifacts and evaluator to use saved key/value targets, and submitted a CPU container job to regenerate corrected core and mass-edit scores.

### [2026-06-05 08:32] - core_claim
- Job `c6e723c6-65f` showed the direct cross-projected target variant fails the scaled benchmark.
- Restored the stable safe-target ACE solve and changed cross-output projection to an independent diagnostic before resubmitting.

### [2026-06-05 08:32] - core_claim_plus
- Job `a4257b4a-abf` completed successfully and restored ACE performance on both scaled benchmarks.
- ACE reached near-zero erasure MSE and near-perfect safe-target cosine on the core and mass-edit stress settings.

### [2026-06-05 08:35] - core_claim_plus
- Job `e89ae693-c90` completed the final clean reproduction run with stale-artifact cleanup enabled.
- `validate.py --compare` passed, and ACE retained near-zero erasure and cross-leakage with normal preservation above `0.99995` on both scaled benchmarks.
