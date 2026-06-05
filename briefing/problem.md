# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

How can a text-to-image diffusion model be edited so that specified unsafe,
copyright-related, biased, or otherwise unwanted concepts are suppressed while
the model still generates normal prompts with high semantic fidelity and image
quality?

## Why It Matters

Text-to-image models can produce harmful or legally risky content. A useful
editing benchmark must test both sides of the goal: unwanted concepts should be
removed, and unrelated generation behavior should not collapse.

## Success Criteria

A successful system reduces the target concept signal, preserves unrelated
concept representations or outputs, keeps prompt alignment high, and does so
without expensive retraining or large model changes.
