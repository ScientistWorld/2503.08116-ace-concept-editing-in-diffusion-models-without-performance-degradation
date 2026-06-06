# Experiment Overview

## sd15_object_erasure_image_core
Tests whether concept editing changes actual Stable Diffusion v1.5 image
outputs for targeted object prompts while preserving semantic alignment on
unrelated prompts. This is the minimum image-level experiment used to move
beyond representation-only evidence.

## scaled_representation_core
Tests the core trade-off in concept editing: targeted concepts should be moved
toward protected safe behavior while unrelated normal concepts remain close to
their original representations. This is the minimum runnable setting in this
workspace and should be treated as representation-level evidence only.

## scaled_medium_edit
Tests the same trade-off with more targeted concepts edited at once, while the
problem remains within the benchmark's configured editable capacity. This gives
future agents a second non-stress setting beyond the minimum core benchmark.

## scaled_mass_edit_stress
Tests the same trade-off with more targeted concepts edited at once. This is a
harder setting for preservation and gives future agents a second axis beyond
the minimum core benchmark. It can expose capacity limits and should be read as
a stress test rather than standalone evidence of full image-level behavior.
