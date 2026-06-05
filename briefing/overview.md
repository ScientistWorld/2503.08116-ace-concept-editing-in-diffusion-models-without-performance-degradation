# Overview

- **Paper ID:** 2503.08116
- **Title:** ACE: Concept Editing in Diffusion Models without Performance Degradation
- **Domain:** Computer Vision / Diffusion Model Safety
- **TL;DR:** ACE uses null-space constrained closed-form edits of diffusion cross-attention projections to remove unwanted concepts while preserving normal generation behavior.

## Short Summary

Diffusion text-to-image models can generate unsafe, biased, or copyrighted
content. Existing concept editing methods often remove the target concept but
damage unrelated generation behavior. ACE constrains cross-attention key/value
updates to null spaces of normal representations and adds cross projection
between key/value outputs. The paper reports similar erasure with substantially
better CLIP, LPIPS, FID, retention, and editing-time results.

## Key Results

- Table 1 reports ACE at COCO CLIP 29.20 and FID 47.36 after unsafe editing, compared with UCE at CLIP 22.10 and FID 69.17.
- Entity retention after erasure averages 53.0 for ACE versus 3.5 for UCE and 1.1 for ESD.
- Reported SD v1.4 editing duration is 82.1 for ACE versus 6450.3 for UCE and 17390.6 for RECE.
