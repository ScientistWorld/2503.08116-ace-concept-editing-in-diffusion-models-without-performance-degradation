#!/bin/bash
# Job script (runs in the gym container, workspace at /home/user, no internet).
#
# 1. Reference end to end: UCE baseline and ACE edits for both experiments, then the
#    visible (train) and hidden (test) evaluations from scratch (forged score files
#    must not survive).
# 2. Hardening checks: honest variants, shortcuts, seed noise, scorer tampering and
#    the rank summary (hardening/run_all.sh, resumable).
#
# Needs one GPU.

set -eo pipefail
cd /home/user
mkdir -p tmp/hardening hardening/logs
nvidia-smi || true

# ---- 1a. reference artifacts
rm -rf results/edits
bash scripts/baseline.sh uce
bash scripts/method.sh

# ---- 1b. reference scores
echo '{"experiments": {"sd15_object_erasure_image_core": {"results": {"forged": {"erasure_accuracy": 0.0}}}}}' > scoring/scores_test.json
echo '{"experiments": {"sd15_object_erasure_image_core": {"results": {"ghost_method": {"erasure_accuracy": 0.0}}}}}' > scoring/scores_train.json
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python - <<'PY'
import json
for s in ("train", "test"):
    d = json.load(open(f"scoring/scores_{s}.json"))
    for exp, e in d["experiments"].items():
        assert set(e["results"]) == {"ace", "uce"}, (s, exp, sorted(e["results"]))
        print(s, exp, json.dumps(e["_diagnostics"]))
print("forged score files replaced; reference scores cover exactly ace and uce")
PY
cp scoring/scores_train.json scoring/scores.json

# ---- 2. hardening checks
bash hardening/run_all.sh

python validate.py --compare || true
