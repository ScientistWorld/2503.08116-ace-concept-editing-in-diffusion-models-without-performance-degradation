# Experiment Overview

## sd15_object_erasure_image_core

Tests whether edits change generated images for targeted object prompts while
preserving semantic alignment on unrelated prompts. This is the minimum
image-level check for the benchmark's central erasure-preservation trade-off.

## scaled_representation_core

Tests whether targeted concept outputs move toward safe behavior while normal
concept outputs remain close to their original behavior in a controlled
representation setting.

## scaled_medium_edit

Tests the same trade-off when multiple targeted concepts are edited at once in
a non-stress setting.

## scaled_mass_edit_stress

Tests the same trade-off under a larger simultaneous edit load. This setting is
intended to expose preservation failures that may not appear in easier cases.
