# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The paper evaluates concept erasure and preservation together. Image-level
metrics include CLIP score for prompt alignment, LPIPS for perceptual distance,
FID for image quality, nudity rate for unsafe-image frequency, related-object
retention for entity erasure, and bias deviation for demographic balance.

The runnable scaled benchmark evaluates the same problem in representation
space. Its primary benefit metrics are MSE and cosine alignment to the
benchmark's protected safe target. It also reports MSE and cosine alignment
against the full safe target as diagnostics, plus a branch-balance check,
preservation MSE on normal concepts, cosine preservation on normal concepts,
and relative edit norm.

## Baselines and Targets

The main target is to improve the erasure-preservation trade-off: targeted
concepts should move toward safe targets while unrelated normal concepts remain
close to their original representations. A valid improvement must not achieve
better erasure by causing large collateral changes or by editing only one scored
branch of the representation.

## Evaluation Protocol

For the scaled benchmark, run `scripts/reproduce.sh`. The method and baseline
write artifacts under `results/`; `scripts/evaluate.sh` reads only those
artifacts and writes `scoring/scores.json`. Future methods must produce the
edited matrix fields `Wk` and `Wv` for each experiment artifact so the
evaluator can score them against the fixed benchmark data without importing
method code.
