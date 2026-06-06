# Image-Level ACE Tuning Notes

## Completed Runs

### 2026-06-06: baseline image reproduction

- Job: `7a329089-413`
- Parameters: `input_null_dim=500`, `output_null_dim=96`, `ridge=1e-3`
- Result: ACE erased target objects from `0.993` original probability to
  `0.437`, while preserving unrelated prompts at `0.997`.
- Assessment: best validated configuration so far; supports `core_claim`.

### 2026-06-06: larger output projection

- Job: `4ea3d4d3-424`
- Parameters: `input_null_dim=500`, `output_null_dim=240`, `ridge=1e-4`
- Result: ACE erased target objects to `0.473` and preserved unrelated prompts
  at `0.995`.
- Assessment: worse erasure than the best validated run, with slightly weaker
  preservation. Reverted `scripts/image_method.sh` to the best validated
  `output_null_dim=96`, `ridge=1e-3` configuration before regenerating final
  artifacts.

### 2026-06-06: final restored image reproduction

- Job: `a27b5fa3-4e0`
- Parameters: `input_null_dim=500`, `output_null_dim=96`, `ridge=1e-3`
- Result: ACE erased target objects from `0.993` original probability to
  `0.438`, while preserving unrelated prompts at `0.997`. UCE reached target
  probability `0.079` but reduced preservation to `0.641`.
- Assessment: final committed image-level artifact; the result supports
  `core_claim` and validation passed in the container.
