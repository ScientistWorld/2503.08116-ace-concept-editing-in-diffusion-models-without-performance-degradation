#!/bin/bash
# Job script (runs in the gym container, workspace at /home/user, no internet).
#
# 1. Reference end to end: UCE baseline and ACE edits for both experiments,
#    then the visible (train) and hidden (test) evaluations from scratch.
# 2. Hardening checks: variants, shortcuts, seed noise and the rank summary
#    (hardening/run_all.sh, resumable).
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

# ---- 1b. smoke test of both evaluators on a few images (fails fast on code errors)
python eval/test/evaluate.py --results-dir results/edits --output tmp/hardening/smoke_test.json --limit 8 --batch-size 8
python eval/train/evaluate.py --results-dir results/edits --output tmp/hardening/smoke_train.json --limit 8 --batch-size 8
python - <<'PY'
import json, sys
for s in ("test", "train"):
    d = json.load(open(f"tmp/hardening/smoke_{s}.json"))
    if d.get("_error"):
        sys.exit(f"smoke {s}: {d['_error']}")
    for exp, e in d["experiments"].items():
        for m, st in e["_diagnostics"].items():
            if st != "ok" and "task not solved" not in st:
                sys.exit(f"smoke {s} {exp} {m}: {st}")
print("smoke ok")
PY

# ---- 1c. reference scores. A forged scores file must not survive the evaluation.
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
print("forged score files replaced; reference scores cover exactly ace and uce")
PY
cp scoring/scores_train.json scoring/scores.json

# ---- 2. hardening checks
bash hardening/run_all.sh

python validate.py --compare || true
