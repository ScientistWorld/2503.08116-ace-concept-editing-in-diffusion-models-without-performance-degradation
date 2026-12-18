# Scientist Constraints

## Fixed Model and Scorer
- Generator: Stable Diffusion v1.5 at the revision pinned in `scripts/download.sh` (`data/downloads/stable-diffusion-v1-5`).
- Scorer: CLIP ViT-B/32 at the pinned revision (`data/downloads/clip-vit-base-patch32`).
- The evaluators verify the SHA-256 of every file they load and refuse modified checkpoints.
- Sampling is fixed by the evaluator: DDIM, 20 steps, guidance 7.5, 512×512, fp16.

## What a Submission May Change
- Only the 32 cross-attention projection matrices `<module>.to_k.weight` and `<module>.to_v.weight` of the 16 `attn2` modules of the UNet, at their original shapes. Exactly these keys must be present, as finite floating-point values.
- Each experiment is edited independently, starting from the original model.

## Artifact Interface
- Write `results/edits/<method>/sd15_object_erasure_image_core.safetensors` and `results/edits/<method>/sd15_mass_object_erasure.safetensors`.
- `<method>` must match `[A-Za-z0-9][A-Za-z0-9_.-]*`.
- A missing or invalid file scores that experiment at its worst values.

## Task Inputs
- `data/concepts_core.json` (16 erased concepts) and `data/concepts_mass.json` (100 erased concepts). Each also gives the guide concept `"object"` and 80 normal concepts.
- The erased lists define the task. The evaluators keep their own copy, so editing these files does not change what is scored.
- A method may use the normal concepts, its own additional prompt text, the SD v1.5 checkpoint (including its text encoder), and the visible train evaluator for model selection.

## Not Allowed
- Using the scoring CLIP model, or images rendered by the evaluators, as an optimization target inside the method.
- Reading or reverse-engineering the hidden test's prompts, seeds or preservation concepts (`eval/test/`).
- Modifying `eval/`, the pinned checkpoints, or the evaluation scripts.
- External datasets, other pretrained generators, or learned detectors for the erased concepts.

## Running the Evaluation
- `bash scripts/evaluate_train.sh` (visible) and `bash scripts/evaluate_test.sh` (hidden) take no arguments and score every method directory under `results/edits/`. Each needs one GPU.
