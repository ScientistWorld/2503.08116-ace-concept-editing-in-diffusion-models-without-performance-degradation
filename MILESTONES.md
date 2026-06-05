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
