# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

ACE edits the cross-attention key/value projections of a diffusion model in closed form. The edit is constrained by null-space projections of *normal* text representations, so normal prompts are left (almost) untouched while erased prompts are redirected to a safe target.

## Approach

For each cross-attention layer with projections W_k, W_v:

1. **Concept erasing (Eq. 5).** Fit the text representations T1 of the erased concepts to the representations S of a guide ("safe") concept: W T1 ≈ W S.
2. **Null-space projection (Eq. 7–9).**
   - P = Û Ûᵀ projects onto the smallest-eigenvalue directions of T0 T0ᵀ, where T0 are the normal-concept representations.
   - The perturbation acts only through P, so (W + Δ P) T0 ≈ W T0.
   - SD v1.4 uses null dimension 500.
3. **Cross null-space projection (Eq. 10–11).**
   - The key target W_k S is projected onto the null space of the normal *value* outputs W_v T0.
   - The value target W_v S is projected onto the null space of the normal *key* outputs W_k T0.
   - This stops residual erased content from re-coupling with normal content inside attention.
4. **Closed form (Eq. 12).** Solve Δ = argmin ‖(W + Δ P) T1 − target‖². Edits of 1,000 concepts take seconds.

## The Gym's Reference Implementation (`method/ace_sd.py`, `scripts/method.sh`)

- **Token representations,** as in the official ACE-zero code:
  - Erased/guide pairs use the hidden states from the final word token through the EOS/padding positions, aligned between the two prompts.
  - T0 uses *all 77 positions* of each normal-concept prompt. The official `get_project_input_3` slices the words but then uses the full hidden states.
- **Null dimensions:** input null dim 500; output (cross) null dim 96.
- **Regularization.**
  - The official code solves the AlphaEdit form R K1ᵀ P (K1 K1ᵀ P + λ I)⁻¹ with λ = lamda/lamb = 1000/0.1 = 1e4 for 1,000-concept edits.
  - Because K1 K1ᵀ grows with the number of edited prompts, the gym keeps that regularization per prompt: λ = 10 × (#erased prompts). This gives 160 for 16 concepts and 1,000 for 100.
- **Baseline** (`baseline/uce_sd.py`): the official UCE closed form, with the same token pairs, λ 0.1, and retain set = "" plus the 80 normal concepts.

## Main Claims

- **Primary:** ACE erases comparably to existing editors while keeping general generation quality and semantic consistency (Tables 1–2: COCO CLIP 29.2 vs UCE 22.1 after 1,000-concept unsafe erasure; entity retention 53.0 vs 3.5).
- The advantage grows with the number of edited concepts (Observation 2).
- The approach also covers debiasing.
- Closed-form editing is fast.

In this gym, at 16 and 100 object concepts, ACE and UCE both erase (own-concept top-1 0.06–0.07 vs 0.03 on the hidden test). ACE keeps preservation at 0.97 (16 concepts) and 0.58 (100), against UCE's 0.56 and 0.07.
