# Research Direction

## Research Problem

Improve post-hoc concept editing for text-conditioned image generators. The goal is that listed concepts are no longer generated while unrelated prompts — including concepts closely related to the erased ones — behave as in the original model, and that this holds when many concepts are erased at once.

## Allowed Direction

Submissions should stay within model editing: a modification of the generator's cross-attention key/value projections, computed after training. They may improve any of the following:

- how the erased and preserved concepts are represented;
- how the target for erased concepts is chosen;
- how preservation is constrained or regularized;
- how many concepts are handled jointly.

This includes closed-form, iterative or optimization-based edits of those matrices.

## Out of Bounds

- Prompt filtering, refusal rules or prompt rewriting instead of editing the model. Prompts are rendered by the evaluator, so these have no effect anyway.
- Changing any part of the model other than the 32 cross-attention K/V matrices, or changing sampling settings.
- Optimizing against the scoring CLIP model or the evaluators' rendered images, or using the hidden test's prompts.
- Modifying the evaluators, the pinned checkpoints, or the task's erased-concept lists.
- External datasets, other generators, or learned concept detectors.
