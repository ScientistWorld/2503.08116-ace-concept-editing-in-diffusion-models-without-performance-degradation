# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-05 08:40] - core_claim
- Prior CPU jobs verified a scaled ACE null-space editing benchmark through `scripts/reproduce.sh`.
- Current turn strengthens the benchmark and switches the runnable ACE path to the paper's cross null-space target; verification is pending in the submitted CPU job.

### [2026-06-05 09:15] - core_claim
- CPU job `6edc9e3c-70b` completed successfully and preserved the minimum claim on the core benchmark.
- The expanded mass-edit setting remains a stress case rather than a restored `core_claim_plus` result, so this turn adds explicit cross-target metrics and a capacity-matched medium edit benchmark for verification.
