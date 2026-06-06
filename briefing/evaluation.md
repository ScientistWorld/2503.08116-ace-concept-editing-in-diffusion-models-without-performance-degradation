# Evaluation

## Metrics

The benchmark measures concept suppression and preservation together.

The image-level experiment scores generated images with a frozen CLIP model.
Target prompts should become less aligned with the unwanted target concept,
while unrelated prompts should remain aligned with their requested content. The
evaluation also reports the average relative size of the model update as a
constraint metric.

The representation-level experiments provide controlled diagnostics for the
same trade-off. They measure how close targeted outputs move to safe targets,
how much unrelated normal outputs drift from their original behavior, whether
both scored branches are handled consistently, and how large the submitted
update is.

## Baselines and Targets

The main target is the erasure-preservation trade-off. A valid improvement must
not get better erasure by causing large collateral drift, by damaging unrelated
prompts, or by changing the fixed benchmark inputs.

## Evaluation Protocol

Run:

```bash
bash scripts/evaluate.sh
```

The evaluator reads artifacts already written under `results/` and writes
`scoring/scores.json`. It scores saved artifacts rather than importing or
executing a submission's implementation.

For the image-level experiment, submissions must provide generated images and a
manifest under `results/image_level/` using the fixed prompt and seed layout.
For representation-level experiments, submissions must provide JSON artifacts
with the edited arrays named by the evaluator. Fixed benchmark inputs are
loaded from `data/`, not from the submitted method code.
