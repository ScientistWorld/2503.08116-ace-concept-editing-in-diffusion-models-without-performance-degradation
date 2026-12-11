#!/bin/bash
# Candidate better variant (image): as variant_better_img_official_tokens, plus
# more edit data: each erased/normal concept also in the templates
# "a photo of a {c}", "a picture of a {c}", "an image of a {c}".
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_begin "$0"
rt_gen_images ace_tokens_templates --mode ace --embedding tokens_templates --gen-seeds 11,23 --extended
rt_install_images_as_ace "$RT_IMG/ace_tokens_templates"
rt_train_eval "$OUT"
rt_hidden_test "$OUT"
