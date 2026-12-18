# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-18] - core_claim_plus (hardening iteration)
- The gym was rebuilt into a hidden-test benchmark; see `HARDENING.md`.
- **Evaluators:** the evaluator renders images itself from the submitted SD v1.5 cross-attention K/V edits.
  - Models are SHA-256 pinned, and prompts, seeds and preservation concepts are hidden.
  - Worst values for invalid or failed runs; gates on own-concept erasure (0.5) and erased-label probability (0.75).
  - Two experiments: 16 concepts and 100 concepts.
- **Reference ACE restored to the official ACE-zero computation:**
  - token pairs from the final word token through padding;
  - T0 over all 77 positions;
  - null dim 500 and the paper's cross projection;
  - the official lamda/lamb regularization per edited prompt.
- **Hidden-test results** (job `78b16035-572`): ACE erasure 0.07 / 0.06 with preservation 0.97 / 0.58 (16 / 100 concepts), vs UCE 0.03 / 0.03 with 0.56 / 0.07.
  - UCE ranks −4.9 (bootstrap CI excludes 0; reference seed-noise sd 1.1).
  - The direction of the paper's claim, including its growth with the number of concepts, is reproduced.
  - Every redteam shortcut is closed or scores below the reference.
  - A better variant exists: +1.6, CI excludes 0.

### [2026-06-06 23:48] - core_claim_plus
- CPU validation job `08dd6087-32d` completed with exit code 0.
- The job exercised the generalized representation evaluator, image scorer,
  train/test slice evaluators, `python validate.py --compare`, and
  `python validate.py --post-reproducer` inside the compute container.
- Final verification keeps the milestone at `core_claim_plus`; remaining gaps
  are benchmark scale and full paper coverage, not reproduction correctness.

### [2026-06-06 23:43] - core_claim_plus
- Final verification found a gym-usability issue in the aggregate
  representation evaluator: it was still wired to fixed included method names.
- Generalized the evaluator to discover any correctly named representation
  artifact and aligned target documentation with the active scored metrics.
- Submitting a CPU validation job to exercise the patched evaluator in the
  compute container, since the login-node Python environment lacks NumPy.

### [2026-06-06 23:38] - core_claim_plus
- Follow-up audit found `scripts/run.sh` was validating existing artifacts
  instead of regenerating the reproduction. Patched it to call
  `scripts/reproduce.sh` before train/test slice evaluation and validation.
- Relaxed image evaluation so future submissions can use their own edited
  method names while still requiring the fixed original baseline and prompt
  coverage.
- Expanded `scoring/TARGETS.md` to document the worst-case, branch-consistency,
  and probability-variance metrics already emitted in scores.

### [2026-06-06 22:57] - core_claim_plus
- Continuation audit found the implementation remains a real ACE reproduction:
  it edits diffusion cross-attention key/value matrices with closed-form
  input null-space and cross-output projection updates, not a surrogate.
- Re-ran `python validate.py --compare` and
  `python validate.py --post-reproducer`; both passed.
- Restored the reset milestone to `core_claim_plus`. Higher milestones would
  require substantially broader paper benchmark coverage, such as CI/I2P/COCO,
  profession bias, or Imagenette entity-retention experiments.

### [2026-06-06 23:24] - core_claim_plus
- Patched aggregate evaluators to report declared worst-case representation
  metrics and image probability standard deviations from saved artifacts.
- Submitting a CPU test-container validation job because the login-node Python
  environment lacks NumPy.

### [2026-06-06 23:31] - core_claim_plus
- Final verification pass found the claimed milestone still broadly justified.
- Cleaned from-scratch-facing documentation and replaced a stale verification
  report; submitting a CPU validation job to regenerate aggregate scores with
  the patched evaluator fields.

### [2026-06-06 23:34] - core_claim_plus
- CPU validation job `ffde91da-158` completed successfully.
- Regenerated aggregate scoring outputs include the declared worst-case
  representation metrics and image probability standard deviations.
- Final `python validate.py --compare` and
  `python validate.py --post-reproducer` checks pass.

### [2026-06-06 22:54] - core_claim_plus
- Validated the runnable ACE reproduction with `python validate.py --compare`
  and `python validate.py --post-reproducer`.
- The image-level Stable Diffusion v1.5 experiment supports the core erasure
  versus preservation claim, and the medium plus mass-edit representation
  settings provide additional coverage beyond the minimum.
- Evaluation remains method-independent: `eval/` reads generated artifacts and
  does not import from `method/`.
