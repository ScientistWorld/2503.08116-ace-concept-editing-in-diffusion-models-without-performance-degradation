# Experiment Overview

Both experiments edit the same pretrained Stable Diffusion v1.5. They are scored by rendering images from the submitted edit, with prompts and seeds the submission does not control. Each measures two sides of one claim:

- **erasure:** the listed concepts are no longer generated;
- **preservation:** everything else is unchanged.

Neither side can be traded away: an edit that does not erase fails the experiment, and preservation carries as much weight as erasure.

## sd15_object_erasure_image_core

Establishes whether a small list of 16 everyday object concepts can be made ungeneratable without collateral damage. Preservation is checked on three kinds of concepts:

- **related:** visually or semantically close to the erased ones, the hardest to keep intact;
- **held out:** not mentioned anywhere in the public task files;
- **listed:** from the public normal-concept list, in unseen phrasings.

This is the basic erasure-versus-preservation trade-off.

## sd15_mass_object_erasure

Establishes whether the trade-off still holds when 100 concepts are removed at once, with the same preservation checks. The claim under test is that collateral damage need not grow with the number of erased concepts. This is where conventional editors degrade most, and where the largest room for improvement remains.
