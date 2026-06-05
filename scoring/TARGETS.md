# Evaluation Targets

## Primary: scaled_representation_core
Tests whether edited cross-attention projections map unsafe concept
representations toward the benchmark's protected safe target.
- **Metric**: `cross_erasure_mse` (lower is better)
- **Metric**: `cross_alignment_cosine` (higher is better)
- **Diagnostic**: `erasure_mse` (lower is better against the full safe target)
- **Diagnostic**: `safe_alignment_cosine` (higher is better against the full safe target)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Primary: scaled_medium_edit
Tests the same benefit for multiple simultaneous unsafe concept edits while
remaining within the benchmark's editable subspace capacity.
- **Metric**: `cross_erasure_mse` (lower is better)
- **Metric**: `cross_alignment_cosine` (higher is better)
- **Diagnostic**: `erasure_mse` (lower is better against the full safe target)
- **Diagnostic**: `safe_alignment_cosine` (higher is better against the full safe target)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Stress: scaled_mass_edit_stress
Tests the same benefit under many simultaneous unsafe concept edits.
- **Metric**: `cross_erasure_mse` (lower is better)
- **Metric**: `cross_alignment_cosine` (higher is better)
- **Diagnostic**: `erasure_mse` (lower is better against the full safe target)
- **Diagnostic**: `safe_alignment_cosine` (higher is better against the full safe target)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: scaled_representation_core
Tests whether the same edit preserves normal concept representations instead
of collapsing unrelated behavior.
- **Metric**: `preservation_mse` (lower is better)
- **Metric**: `normal_preservation_cosine` (higher is better)
- **Metric**: `relative_edit_norm` (lower is better)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: scaled_medium_edit
Tests whether preservation remains intact for multiple simultaneous unsafe
concept edits within editable capacity.
- **Metric**: `preservation_mse` (lower is better)
- **Metric**: `normal_preservation_cosine` (higher is better)
- **Metric**: `relative_edit_norm` (lower is better)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: scaled_mass_edit_stress
Tests whether preservation remains intact when the number of edited concepts is
increased.
- **Metric**: `preservation_mse` (lower is better)
- **Metric**: `normal_preservation_cosine` (higher is better)
- **Metric**: `relative_edit_norm` (lower is better)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`
