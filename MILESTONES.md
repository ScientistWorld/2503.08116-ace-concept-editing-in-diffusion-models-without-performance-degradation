# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-06 22:54] - core_claim_plus
- Validated the runnable ACE reproduction with `python validate.py --compare`
  and `python validate.py --post-reproducer`.
- The image-level Stable Diffusion v1.5 experiment supports the core erasure
  versus preservation claim, and the medium plus mass-edit representation
  settings provide additional coverage beyond the minimum.
- Evaluation remains method-independent: `eval/` reads generated artifacts and
  does not import from `method/`.
