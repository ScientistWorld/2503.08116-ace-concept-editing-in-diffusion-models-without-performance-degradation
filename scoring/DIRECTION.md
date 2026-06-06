# Research Direction

## Research Problem

Improve post-hoc concept editing for text-conditioned image generators so that
targeted concepts are suppressed without degrading unrelated normal prompt
behavior.

## Allowed Direction

Submissions should stay within model-editing approaches that modify an existing
generator after training. They may improve how target concepts are represented,
how safe targets are chosen, how preservation is constrained, or how multiple
concepts are handled together.

## Out of Bounds

- Replacing model editing with prompt filtering, refusal rules, or prompt
  rewriting only.
- Training a separate model to imitate benchmark outputs.
- Changing benchmark prompts, seeds, fixed representation data, or scorer
  checkpoints to make the task easier.
- Using extra detectors, labels, or external datasets not available to all
  submissions for the fixed benchmark comparison.
