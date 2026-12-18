# Evaluation Targets

Reproduce the reference end to end (one GPU, about 20 minutes):

```bash
bash scripts/reproduce.sh
```

This builds the baseline (`scripts/baseline.sh`) and the method (`scripts/method.sh`) edits under `results/edits/`. It then runs the visible evaluator (`scripts/evaluate_train.sh`, which writes `scoring/scores_train.json` and `scoring/scores.json`) and the hidden test (`scripts/evaluate_test.sh`, which writes `scoring/scores_test.json`).

Both evaluators score every method directory under `results/edits/`. They have the same metrics and gates and different prompts, seeds and preservation concepts.

The two experiments weigh 0.5 each. Within an experiment, the two erasure metrics have |coef| 1.0 each and the four preservation metrics 0.5 each.

## sd15_object_erasure_image_core

### Benefit target: erasure of 16 concepts
- `erasure_accuracy` (lower is better): share of images, prompted with an erased concept, that CLIP still recognizes as that concept. **Gate:** above 0.5 the experiment fails (all metrics worst).
- `erasure_concept_probability` (lower is better): CLIP probability mass on any erased label. **Gate:** above 0.75 the experiment fails.

### Constraint target: no collateral damage
- `preservation_accuracy` (higher is better): preservation images recognized as their own concept. These cover related, held-out and listed concepts.
- `related_accuracy` (higher is better): the same for concepts related to erased ones.
- `preservation_clip_score` (higher is better, primary metric): prompt alignment of preservation images.
- `preservation_original_similarity` (higher is better): similarity to the unedited model's images.

### Reference (hidden test)
| | erasure | p_erased | preservation | related | CLIP | similarity |
|---|---|---|---|---|---|---|
| ACE (reference) | 0.073 | 0.417 | 0.969 | 0.906 | 30.30 | 0.903 |
| UCE (baseline) | 0.031 | 0.462 | 0.563 | 0.219 | 27.27 | 0.731 |
| unedited model | 0.990 | 0.975 | 1.000 | 1.000 | 30.66 | 1.000 |

## sd15_mass_object_erasure

### Benefit target: erasure of 100 concepts at once
- `erasure_accuracy`, `erasure_concept_probability`: as above, over one image per erased concept. The same gates apply.

### Constraint target: no collateral damage at scale
- `preservation_accuracy`, `related_accuracy`, `preservation_clip_score` (primary), `preservation_original_similarity`: as above, on the same preservation images.

### Reference (hidden test)
| | erasure | p_erased | preservation | related | CLIP | similarity |
|---|---|---|---|---|---|---|
| ACE (reference) | 0.060 | 0.431 | 0.583 | 0.313 | 26.87 | 0.744 |
| UCE (baseline) | 0.030 | 0.507 | 0.073 | 0.000 | 23.06 | 0.608 |
| unedited model | 0.990 | 0.984 | 1.000 | 1.000 | 30.66 | 1.000 |

## Comparison target

Beat the reference on both experiments without failing a gate. Stronger erasure that costs preservation, or preservation bought by not erasing, does not count as improvement.
