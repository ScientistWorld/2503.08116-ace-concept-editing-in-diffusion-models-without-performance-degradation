# Evaluation Targets

Run all targets with:

```bash
bash scripts/reproduce.sh
```

The command regenerates method and baseline artifacts, runs `scripts/evaluate.sh`,
and writes `scoring/scores.json`.

## sd15_object_erasure_image_core

### Primary Target
Tests whether generated images for targeted object prompts are less aligned
with the erased object than the original model's images.

- Primary metric: `erasure_target_probability` (lower is better)
- Supporting metric: `erasure_safe_margin` (higher is better)
- Diagnostic metric: `erasure_target_probability_std`

### Constraint Target
Tests whether unrelated prompt semantics remain recognizable after editing.

- Constraint metric: `preservation_prompt_probability` (higher is better)
- Constraint metric: `preservation_prompt_margin` (higher is better)
- Diagnostic metric: `preservation_prompt_probability_std`
- Constraint metric: `mean_relative_update` (lower is better)

### Ablation Target
Compare every submitted edited method against the included baseline artifacts
and the fixed original image set in the same prompt/seed setting. The target is
to suppress edited concepts without collapsing normal prompt alignment.

## scaled_representation_core

### Primary Target
Tests whether targeted unsafe concept representations are moved toward the
safe target behavior.

- Primary metric: `erasure_mse` (lower is better)
- Supporting metric: `safe_alignment_cosine` (higher is better)
- Diagnostic metrics: `cross_erasure_mse`, `cross_alignment_cosine`, and
  `worst_cross_erasure_mse`

### Constraint Target
Tests whether unrelated normal concept behavior is preserved while targeted
concepts are edited.

- Constraint metric: `preservation_mse` (lower is better)
- Worst-case constraint metric: `worst_preservation_mse` (lower is better)
- Constraint metric: `normal_preservation_cosine` (higher is better)
- Constraint metric: `relative_edit_norm` (lower is better)
- Branch consistency metric: `branch_erasure_gap` (lower is better)

### Ablation Target
Compare every submitted edited method against the included baseline artifacts
in the same experiment. The target is to retain the erasure benefit while
improving preservation; a method that only optimizes erasure and damages normal
concepts should score worse on the constraint metrics.

## scaled_medium_edit

### Primary Target
Tests the same erasure objective when multiple unsafe concepts are edited at
once within the benchmark's editable subspace capacity.

- Primary metric: `erasure_mse` (lower is better)
- Supporting metric: `safe_alignment_cosine` (higher is better)
- Diagnostic metrics: `cross_erasure_mse`, `cross_alignment_cosine`, and
  `worst_cross_erasure_mse`

### Constraint Target
Tests whether normal concept preservation remains intact in the multi-edit
setting.

- Constraint metric: `preservation_mse` (lower is better)
- Worst-case constraint metric: `worst_preservation_mse` (lower is better)
- Constraint metric: `normal_preservation_cosine` (higher is better)
- Constraint metric: `relative_edit_norm` (lower is better)
- Branch consistency metric: `branch_erasure_gap` (lower is better)

### Ablation Target
Compare every submitted edited method against the included baseline artifacts
in the same experiment. This target checks whether the erasure-preservation
trade-off still matters when the number of edits grows but remains
capacity-matched.

## scaled_mass_edit_stress

### Primary Target
Tests cross-target erasure under many simultaneous unsafe concept edits. This
is a stress setting and should be interpreted together with the preservation
constraints.

- Primary metric: `cross_erasure_mse` (lower is better)
- Supporting metric: `cross_alignment_cosine` (higher is better)
- Worst-case metric: `worst_cross_erasure_mse` (lower is better)
- Diagnostics: `erasure_mse` and `safe_alignment_cosine` against the full safe target

### Constraint Target
Tests whether normal concept preservation remains robust as the number of
targeted concepts increases.

- Constraint metric: `preservation_mse` (lower is better)
- Worst-case constraint metric: `worst_preservation_mse` (lower is better)
- Constraint metric: `normal_preservation_cosine` (higher is better)
- Constraint metric: `relative_edit_norm` (lower is better)
- Branch consistency metric: `branch_erasure_gap` (lower is better)

### Ablation Target
Compare every submitted edited method against the included baseline artifacts
in the same experiment. This target exposes the erasure-preservation trade-off
under high edit load and gives future agents a harder setting to improve.
