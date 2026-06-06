# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 22:50] - core_claim
- Implemented ACE's closed-form cross-attention editing procedure with input null-space preservation and cross null-space projected targets.
- Ran validated representation benchmarks plus a Stable Diffusion v1.5 image-level object erasure experiment.
- The image-level run shows ACE suppresses the target concept while preserving unrelated prompt alignment better than the UCE baseline, supporting the paper's central erasure-preservation claim at small scale.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require scaling to the paper's full prompt suites, SD v1.4/v2.1 settings, and larger multi-concept edits.
