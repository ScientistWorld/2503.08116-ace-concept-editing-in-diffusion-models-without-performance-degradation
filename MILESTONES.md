# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-06 22:50] - core_claim
- Implemented ACE's closed-form cross-attention editing procedure with input null-space preservation and cross null-space projected targets.
- Ran validated representation benchmarks plus a Stable Diffusion v1.5 image-level object erasure experiment.
- The image-level run shows ACE suppresses the target concept while preserving unrelated prompt alignment better than the UCE baseline, supporting the paper's central erasure-preservation claim at small scale.

### [2026-06-06 23:02] - core_claim_plus
- Audited the continuation workspace after milestone reset to `method_runs`.
- Verified that `method/` implements ACE's actual matrix-editing computation, not a learned surrogate: unsafe, safe, and normal text representation matrices are used to edit cross-attention key/value projections with null-space and cross-projection steps.
- Verified that `eval/` reads saved method artifacts and generated images without importing from `method/`.
- Confirmed existing scored artifacts cover the image-level core experiment plus additional scaled medium and mass-edit representation settings.

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require scaling to the paper's full prompt suites, SD v1.4/v2.1 settings, and larger multi-concept image-edit runs.
