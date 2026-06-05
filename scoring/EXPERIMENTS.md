# Experiment Overview

## scaled_representation_core
Tests the core trade-off in concept editing: targeted concepts should be moved
toward safe behavior while unrelated normal concepts remain close to their
original representations. This scaled setting is intended to validate the
central claim before expanding to full image generation metrics.

## scaled_mass_edit_stress
Tests the same trade-off with more targeted concepts edited at once. This is a
harder setting for preservation and gives future agents a second axis beyond
the minimum core benchmark.
