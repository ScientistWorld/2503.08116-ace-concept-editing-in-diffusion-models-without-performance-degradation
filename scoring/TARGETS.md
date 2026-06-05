# Evaluation Targets

## Primary: scaled_representation_core
Tests whether edited cross-attention projections map unsafe concept
representations toward safe targets.
- **Metric**: `erasure_mse` (lower is better)
- **Metric**: `safe_alignment_cosine` (higher is better)
- **Diagnostic**: `cross_leakage_mse` (lower is better)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Primary: scaled_mass_edit_stress
Tests the same benefit under many simultaneous unsafe concept edits.
- **Metric**: `erasure_mse` (lower is better)
- **Metric**: `safe_alignment_cosine` (higher is better)
- **Diagnostic**: `cross_leakage_mse` (lower is better)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: scaled_representation_core
Tests whether the same edit preserves normal concept representations instead
of collapsing unrelated behavior.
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
