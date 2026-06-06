# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 22:20] - method_runs
- Existing scaled representation-space implementation runs ACE's closed-form cross-attention matrix update end to end.
- Representation evaluation validates erasure, cross-projected alignment, and normal-concept preservation on tracked deterministic benchmarks.
- Next submitted job runs the real Stable Diffusion v1.5 image-level experiment needed to test the core erasure-preservation claim.

### [2026-06-06 22:24] - none
- Continuation audit reset the claimed milestone to `none`.
- Current code contains the corrected ACE projected update, but saved artifacts predate that change and must be regenerated in the container.
- Next submitted job will re-establish `method_runs` and attempt the image-level `core_claim` experiment.

### [2026-06-06 22:36] - core_claim
- GPU job `7a329089-413` completed successfully with one GPU and generated the Stable Diffusion v1.5 image-level artifacts.
- ACE reduced erased-object CLIP target probability from `0.993` to `0.437` while preserving unrelated prompt probability at `0.997`, compared with UCE preservation at `0.648`.
- The scored artifact includes the required benefit and constraint metrics, and `python validate.py --compare` passed inside the container.

## Stop Justification
- Not stopped. Continuing with a tuned image-level ACE projection to improve erasure strength while preserving the achieved constraint behavior.
