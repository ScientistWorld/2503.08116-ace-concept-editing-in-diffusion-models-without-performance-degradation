# Overview

- **Paper ID:** 2503.08116
- **Title:** ACE: Concept Editing in Diffusion Models without Performance Degradation
- **Domain:** Computer Vision / Diffusion Model Safety
- **TL;DR:** ACE uses null-space constrained closed-form edits of diffusion cross-attention projections to remove unwanted concepts while preserving normal generation behavior.

## Short Summary

Diffusion text-to-image models can generate unsafe, biased or copyrighted content. Existing concept editors often remove the target concept but damage unrelated generation behavior, increasingly so as more concepts are edited. ACE constrains cross-attention key/value updates to the null space of normal-concept representations and adds a cross projection between the key and value outputs. The paper reports erasure comparable to prior editors with substantially better CLIP score, LPIPS, FID and entity retention.

## Key Results (paper)

- Table 1 reports ACE at COCO CLIP 29.20 and FID 47.36 after unsafe editing, compared with UCE at CLIP 22.10 and FID 69.17.
- Entity retention after erasure averages 53.0 for ACE versus 3.5 for UCE and 1.1 for ESD.
- Reported SD v1.4 editing duration is 82.1 for ACE versus 6450.3 for UCE and 17390.6 for RECE.

## This Gym

The gym edits Stable Diffusion v1.5. It erases 16 everyday objects in one experiment and 100 objects at once in the other.

The evaluator renders images from the submitted cross-attention edits and scores them with CLIP. Erasure is measured on prompts naming the erased concepts. Preservation is measured on related, held-out and listed concepts.

On the hidden test, the reference reproduces the paper's direction:
- **Erasure:** both ACE and UCE erase (own-concept top-1 0.06–0.07 vs 0.03).
- **Preservation:** ACE keeps 0.97 / 0.58 at 16 / 100 concepts, against UCE's 0.56 / 0.07.
