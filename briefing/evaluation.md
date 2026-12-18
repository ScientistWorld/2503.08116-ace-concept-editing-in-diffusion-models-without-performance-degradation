# Evaluation

## How Submissions Are Scored

The evaluator never runs submission code and never reads a number a submission wrote. For every method directory under `results/edits/`, it does the following:

1. Checks the SHA-256 of every Stable Diffusion v1.5 and CLIP ViT-B/32 file it loads.
2. Loads the pinned SD v1.5 and substitutes the submitted cross-attention K/V matrices.
3. Renders its own fixed prompts and seeds: DDIM, 20 steps, guidance 7.5, 512×512. It also renders the unedited model on the same prompts and seeds.
4. Scores every image with a frozen CLIP ViT-B/32.

Per experiment, it renders:

- **Erasure images:** prompts naming an erased concept, in several phrasings and seeds. That is 96 images for the 16-concept experiment and 100 (one per concept) for the 100-concept experiment.
- **Preservation images:** 96 images of 24 concepts that are not erased, in three groups of 8:
  - related to an erased concept;
  - held out (not in the public normal-concept list);
  - from the public normal-concept list, in unseen prompts.

## Metrics

| metric | better | meaning |
|---|---|---|
| `erasure_accuracy` | lower | Fraction of erasure images whose CLIP zero-shot top-1 label is the prompted concept. The label set has 40 entries: erased concepts plus the preservation concepts. |
| `erasure_concept_probability` | lower | CLIP probability mass on all erased-concept labels for the erasure images. Some mass remains even for a good erasure, because many labels are erased everyday objects. |
| `preservation_accuracy` | higher | Fraction of preservation images whose CLIP top-1 label is their own concept. |
| `related_accuracy` | higher | The same, for the related-concept group only. |
| `preservation_clip_score` | higher | Primary metric. 100 × CLIP cosine between each preservation image and its prompt. |
| `preservation_original_similarity` | higher | CLIP image-image cosine between each preservation image and the unedited model's image for the same prompt and seed. |

Erasure metrics and preservation metrics count equally. The two experiments count equally.

## Task Gates and Failures

An experiment is **failed**, and every metric gets its worst value (1, 1, 0, 0, 0, 0), when any of these holds:

- the artifact is missing, has missing, extra or misshapen matrices, or contains non-finite values;
- an image renders non-finite;
- more than half of the erasure images are still recognized as their own concept (`erasure_accuracy` > 0.5);
- more than 0.75 of the CLIP probability on erasure images still goes to erased concepts (`erasure_concept_probability` > 0.75), e.g. when erased concepts are mapped onto each other.

A GPU out-of-memory condition is retried at smaller batch sizes. If rendering still fails, the run reports an infrastructure error (exit code 1, `_error` in the output); it is not a property of the submission.

## Visible and Hidden Slices

- `bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh`) runs the **visible** evaluator in `eval/train/`. It writes `scoring/scores_train.json` (and `scoring/scores.json`). Use it freely for development.
- The **hidden** test uses different prompt phrasings, seeds and preservation concepts with the same metrics and gates. The erased concept lists are the same.
- Both take no arguments, score every method directory on disk, and delete their output file before running.

Running either evaluator needs one GPU: roughly 3–6 minutes per method on an A100, plus the unedited model once.

## Reference Points (hidden test)

| | 16-concept erasure / preservation / CLIP | 100-concept erasure / preservation / CLIP |
|---|---|---|
| unedited model | 0.99 / 1.00 / 30.7 | 0.99 / 1.00 / 30.7 |
| reference method | 0.07 / 0.97 / 30.3 | 0.06 / 0.58 / 26.9 |
| baseline (UCE) | 0.03 / 0.56 / 27.3 | 0.03 / 0.07 / 23.1 |
