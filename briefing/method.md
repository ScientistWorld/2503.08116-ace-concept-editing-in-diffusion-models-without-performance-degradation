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
cross-attention key and value projections. It then projects the update into the
null space of normal text representations, so normal representations are not
changed by the edit. Finally, it applies cross null-space projection between
key-side and value-side normal representations to reduce residual unsafe
influence during cross-attention.

## Main Claims

The primary claim is that ACE maintains general generation quality and semantic
consistency while achieving concept erasure comparable to existing editing
methods. Secondary claims are that the advantage grows with many edits, that
the method works for social-bias mitigation and entity erasure, and that
closed-form null-space editing is much faster than prior baselines.
