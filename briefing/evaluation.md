# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The benchmark measures concept suppression and preservation together. The
image-level core experiment scores generated images with a frozen CLIP model:
targeted prompts should become less aligned with the unwanted target concept,
while unrelated prompts should remain aligned with their requested content. It
also reports the mean relative parameter update as a constraint metric.

The representation diagnostics evaluate the same trade-off in a controlled
matrix setting. Their primary benefit metrics are MSE and cosine alignment to a
protected safe target. They also report MSE and cosine alignment against the
full safe target as diagnostics, a branch-balance check, preservation MSE on
normal concepts, cosine preservation on normal concepts, and relative edit
norm.

## Baselines and Targets

The main target is to improve the erasure-preservation trade-off: targeted
concepts should move toward safe targets while unrelated normal concepts remain
close to their original representations. A valid improvement must not achieve
better erasure by causing large collateral changes or by editing only one scored
branch of the representation.

## Evaluation Protocol

Run `scripts/reproduce.sh` to regenerate the baseline artifacts, method
artifacts, image outputs, and merged `scoring/scores.json`.

For representation experiments, future methods must write the edited matrix
fields `Wk` and `Wv` for each experiment artifact so `scripts/evaluate.sh` can
score them against the fixed benchmark data without importing method code. For
the image-level experiment, future methods must write a manifest and generated
images in the format produced under `results/image_level/`; `scripts/evaluate_image.sh`
then computes CLIP-based scores from those artifacts without importing method
code.
