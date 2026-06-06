# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-06 22:20] - method_runs
- Existing scaled representation-space implementation runs ACE's closed-form cross-attention matrix update end to end.
- Representation evaluation validates erasure, cross-projected alignment, and normal-concept preservation on tracked deterministic benchmarks.
- Next submitted job runs the real Stable Diffusion v1.5 image-level experiment needed to test the core erasure-preservation claim.

### [2026-06-06 22:24] - none
- Continuation audit reset the claimed milestone to `none`.
- Current code contains the corrected ACE projected update, but saved artifacts predate that change and must be regenerated in the container.
- Next submitted job will re-establish `method_runs` and attempt the image-level `core_claim` experiment.

## Stop Justification
- Not stopped. Continuing toward `core_claim` with the image-level ACE/UCE job.
