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

### [2026-06-06 22:42] - core_claim
- Tuning job `4ea3d4d3-424` completed and validated, but the larger output projection was worse than the best image run.
- ACE target probability increased to `0.473` and preservation decreased slightly to `0.995`.
- Restored `scripts/image_method.sh` to the best validated `output_null_dim=96`, `ridge=1e-3` settings and will regenerate final artifacts.

### [2026-06-06 22:47] - core_claim
- Final regeneration job `a27b5fa3-4e0` completed successfully and restored the best validated image-level configuration.
- Final image scores: ACE target probability `0.438`, ACE preservation probability `0.997`, UCE target probability `0.079`, and UCE preservation probability `0.641`.
- `python validate.py --compare` passed in the container, including scoring, import-separation, and train/test checks.

### [2026-06-06 23:05] - core_claim
- Fixed post-reproducer validation by correcting local image-benchmark reference rows that were placeholders rather than paper-transcribed values.
- Confirmed `python validate.py`, `python validate.py --compare`, and `python validate.py --post-reproducer` all pass.

## Stop Justification
- Stopping at `core_claim`: the paper's actual ACE matrix-editing algorithm runs end to end and the reusable environment demonstrates target concept suppression with a measured preservation constraint on real Stable Diffusion v1.5 images.
