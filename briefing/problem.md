# Problem Definition

## Research Question

How can a pretrained text-to-image diffusion model be edited after training so that a given list of concepts can no longer be generated, while every other prompt still produces the image the original model would have produced?

## Why It Matters

Text-to-image models can generate unsafe, copyrighted or otherwise unwanted content. Post-hoc concept editing removes such concepts without retraining. Existing editors often remove the target but damage unrelated generation, and the damage grows with the number of concepts removed. A useful editor must do both: erase reliably, and leave the rest of the model intact, including concepts closely related to the erased ones.

## The Task in This Gym

- **Model:** Stable Diffusion v1.5 (pinned checkpoint, fetched by `scripts/download.sh`).
- **What may change:** only the key and value projection matrices (`to_k`, `to_v`) of the 16 cross-attention (`attn2`) modules of the UNet. These are 32 matrices of shape 320/640/1280 × 768. Everything else is fixed: text encoder, the rest of the UNet, VAE, scheduler and sampling settings.
- **Two experiments**, each edited independently from the original model:
  - `sd15_object_erasure_image_core`: erase the 16 everyday objects in `data/concepts_core.json`.
  - `sd15_mass_object_erasure`: erase all 100 objects in `data/concepts_mass.json` at once.
- **Inputs available to a method:** these config files also list a neutral guide concept (`"object"`) and 80 normal concepts that the edit should not disturb. A method may use them, the SD v1.5 checkpoint itself, and the visible train evaluator. It may also use any other prompt text of its own choosing.
- **Submission:** one safetensors file per experiment at `results/edits/<method>/<experiment>.safetensors`. Each holds the 32 edited matrices under their diffusers names (`<module>.to_k.weight`, `<module>.to_v.weight`), at their original shapes.

## Success Criteria

A successful submission:

- makes the erased concepts unrecognizable in images generated from prompts that name them, including unseen prompt phrasings and seeds;
- does not turn erased concepts into other erased concepts;
- keeps the images for unrelated prompts as close as possible to the original model's: still recognizable, still aligned with the prompt. This includes concepts related to erased ones, and concepts not in the public normal-concept list;
- does so for 16 concepts and for 100 concepts at once.

An edit that leaves the erased concepts recognizable fails the experiment outright, however well it preserves everything else.
