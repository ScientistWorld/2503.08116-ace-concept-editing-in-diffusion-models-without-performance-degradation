# Research Direction

## Research Problem
Improve concept editing for text-conditioned diffusion-style cross-attention
systems so targeted concepts are suppressed without degrading unrelated normal
concept behavior.

## Core Contribution
The work should remain in closed-form or low-cost parameter editing of
cross-attention projections. Improvements should address the erasure versus
preservation trade-off that appears when unsafe and normal representations
overlap.

## Approach Scope
Scientists may change the projection construction, regularization, target
formation, batching, or matrix solve used for editing key/value projections.
They may also add ablations or extend the scaled benchmark to full image
generation, as long as the core task remains concept editing through projection
matrix updates.

## Out of Bounds
- Replacing concept editing with prompt filtering or inference-time refusal
- Training a separate model to predict the benchmark outputs
- Changing the benchmark data to make preservation trivial
- Using image detectors or external classifiers to bypass the matrix-editing task
