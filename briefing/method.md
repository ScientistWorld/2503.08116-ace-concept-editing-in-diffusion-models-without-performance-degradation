# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

ACE edits diffusion-model cross-attention projection matrices with a
closed-form update constrained by null-space projections. The central
contribution is preserving normal text representations while erasing targeted
unsafe concepts.

## Approach

The method builds unsafe text representations, normal text representations,
and safe alignment targets. It first derives an erasure update for the
cross-attention key and value projections. It then applies a closed-form
projected solve using the normal-representation null-space projector:
`Delta = (R C^T P) (C C^T P + ridge I)^-1`, where `C` is the edited-concept
representation matrix and `R` is the residual to the safe target. This
constrains the update through directions that minimally affect normal
representations. The reproduced method uses cross-output target projection:
key-side safe targets are projected with the value-side normal-output
null-space projector, and value-side safe targets are projected with the
key-side normal-output null-space projector, matching ACE's cross null-space
projection step.

## Main Claims

The primary claim is that ACE maintains general generation quality and semantic
consistency while achieving concept erasure comparable to existing editing
methods. Secondary claims are that the advantage grows with many edits, that
the method works for social-bias mitigation and entity erasure, and that
closed-form null-space editing is much faster than prior baselines.
