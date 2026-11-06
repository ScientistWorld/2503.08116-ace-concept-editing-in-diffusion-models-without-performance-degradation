# ACE: Concept Editing in Diffusion Models without Performance Degradation

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2503.08116"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2503.08116-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2503.08116](https://arxiv.org/abs/2503.08116) |
|:---|:---|
| **Domain** | Computer Vision / Diffusion Model Safety |
| **TL;DR** | ACE uses null-space constrained closed-form edits of diffusion cross-attention projections to remove unwanted concepts while preserving normal generation behavior. |

## Summary

Diffusion text-to-image models can generate unsafe, biased, or copyrighted
content. Existing concept editing methods often remove the target concept but
damage unrelated generation behavior. ACE constrains cross-attention key/value
updates to null spaces of normal representations and adds cross projection
between key/value outputs. The paper reports similar erasure with substantially
better CLIP, LPIPS, FID, retention, and editing-time results.

## Problem

How can a text-to-image generator be modified so that specified unwanted
concepts are suppressed while unrelated prompts still produce semantically
aligned, high-quality images?

## The paper's method

ACE edits diffusion-model cross-attention projection matrices with a
closed-form update constrained by null-space projections. The central
contribution is preserving normal text representations while erasing targeted
unsafe concepts.

## Key results of the paper

- Table 1 reports ACE at COCO CLIP 29.20 and FID 47.36 after unsafe editing, compared with UCE at CLIP 22.10 and FID 69.17.
- Entity retention after erasure averages 53.0 for ACE versus 3.5 for UCE and 1.1 for ESD.
- Reported SD v1.4 editing duration is 82.1 for ACE versus 6450.3 for UCE and 17390.6 for RECE.

## Run it

```bash
pip install sciworld
sw research 2503.08116 --mode innovate --agent claude-code
sw evaluate 2503.08116
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

