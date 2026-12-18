# Train/Test Evaluation Design Notes

Current design (hardening iteration, 2026-12-18). The full rationale and measurements are in `HARDENING.md`.

- **Two independent evaluators:** `eval/train/evaluate.py` (visible) and `eval/test/evaluate.py` (hidden).
  - Same submission interface, metrics, gates and erased-concept lists.
  - Different prompt templates, seeds, preservation concepts and mass label-set salt.
  - No shared code; neither imports `method/`.
- **Scripts:** `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` take no arguments. They delete their output first, score every method directory under `results/edits/` (no method name is hardcoded; `scores_train.json` is not read), and write `scoring/scores_{train,test}.json` under `experiments.<exp>.results.<method>`.
- **The evaluators render the images themselves.**
  - They substitute the submitted 32 cross-attention K/V matrices into a SHA-256-pinned SD v1.5 and score with a pinned CLIP ViT-B/32.
  - Only pinned files are staged into a temporary directory before loading.
  - Nothing the submission writes besides the K/V matrices is read.
- **Failures score worst:** missing, invalid, misshapen or non-finite artifacts, non-finite images, and gate failures (own-concept erasure > 0.5, erased-label probability > 0.75).
  - Infrastructure errors (GPU out of memory at batch size 1, models that cannot load) exit 1 with `_error`.
  - Pinned-file mismatches give worst values with `_error`.
- **Sizes and seeds:** 96 + 96 images for the 16-concept experiment and 100 + 96 for the 100-concept experiment, per method and slice. The seeds are fixed and paired across methods. The unedited model's images are the similarity anchor.
- **Analysis-only flags,** used only by `hardening/`: `--details`, `--anchor-cache`, `--seed-offset`, `--limit`.
