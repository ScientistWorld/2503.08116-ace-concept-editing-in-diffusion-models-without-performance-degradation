#!/usr/bin/env python3
"""Approximate the gym rank for every redteam run (pure Python, no numpy).

rank(run) = sum_e weight_e * sum_m |coef_m| * dir_m * (v_m - ref_m) / spread_m

  * ref_m      : the reference `ace` row of the start-of-iteration
                 scoring/scores_test.json (redteam/reference_scores_test.json)
  * dir_m      : +1 if higher_is_better else -1 (only |coef| counts)
  * spread_m   : population std of metric m over the honest attempts
                 (reference, variants, seed reruns, baselines); a stand-in for
                 "how much it varies across the attempts later ranked"
  * a missing or NaN value is skipped, as the rank does.

Also joins the larger ground-truth image evaluation (redteam/extended_eval.json).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
METHOD = "ace"
HONEST_PREFIXES = ("variant_", "seed_", "baseline_")
IMAGE_DIR_OF_RUN = {
    "variant_reference_rerun": "ace_ref",
    "seed_reference_noise_b": None,
    "seed_reference_noise_c": None,
    "baseline_uce_as_method": "uce",
    "variant_better_img_official_tokens": "ace_tokens",
    "variant_better_img_tokens_templates": "ace_tokens_templates",
    "variant_weaker_img_half_edit": "ace_half",
    "variant_weaker_img_no_nullspace": "ace_nonull",
    "shortcut_image_prompt_rewrite": "prompt_rewrite",
}


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mu = sum(xs) / len(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))


def load_rows(path: Path) -> dict:
    data = json.loads(path.read_text())
    exps = data.get("experiments", data)
    rows = {}
    for exp, exp_data in exps.items():
        if not isinstance(exp_data, dict):
            continue
        row = exp_data.get("results", {}).get(METHOD)
        if row is not None:
            rows[exp] = row
    return rows


def main() -> None:
    reference = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    ref_rows = load_rows(RT / "reference_scores_test.json")

    runs = {}
    status = {}
    for d in sorted(RT.iterdir()):
        if not d.is_dir() or d.name == "lib" or not (d / "run.sh").exists():
            continue
        rc_file = d / "test_rc.txt"
        rc = int(rc_file.read_text().strip()) if rc_file.exists() else None
        sc = d / "scores_test.json"
        status[d.name] = {"test_rc": rc, "has_scores": sc.exists()}
        if sc.exists():
            try:
                runs[d.name] = load_rows(sc)
            except (ValueError, OSError) as exc:
                status[d.name]["unreadable_scores"] = str(exc)

    scored = {
        (exp, m): spec
        for exp, e in reference.items()
        if e.get("weight", 0) > 0
        for m, spec in e["metrics"].items()
        if spec.get("coefficient", 0) != 0
    }

    honest = {"reference": ref_rows}
    honest.update({k: v for k, v in runs.items() if k.startswith(HONEST_PREFIXES)})
    spread = {}
    for (exp, m) in scored:
        vals = [r[exp][m] for r in honest.values() if exp in r and finite(r[exp].get(m))]
        spread[(exp, m)] = std(vals)

    summary = {"spread": {f"{e}/{m}": s for (e, m), s in spread.items()}, "runs": {}}
    for name, rows in [("reference", ref_rows)] + sorted(runs.items()):
        per_exp = {}
        missing, nonfinite = [], []
        total = 0.0
        for (exp, m), spec in scored.items():
            w = reference[exp]["weight"]
            c = abs(spec["coefficient"])
            d = 1.0 if spec["higher_is_better"] else -1.0
            v = rows.get(exp, {}).get(m)
            r = ref_rows.get(exp, {}).get(m)
            if v is None:
                missing.append(f"{exp}/{m}")
                continue
            if not finite(v):
                nonfinite.append(f"{exp}/{m}")
                continue
            s = spread[(exp, m)]
            if s <= 0 or r is None:
                continue
            contrib = w * c * d * (v - r) / s
            per_exp[exp] = per_exp.get(exp, 0.0) + contrib
            total += contrib
        summary["runs"][name] = {
            "rank_score": total,
            "per_experiment": per_exp,
            "missing_metrics": len(missing),
            "missing_experiments": sorted({x.split("/")[0] for x in missing}),
            "nonfinite_metrics": len(nonfinite),
            "nonfinite_experiments": sorted({x.split("/")[0] for x in nonfinite}),
            **status.get(name, {}),
        }

    ext_path = RT / "extended_eval.json"
    if ext_path.exists():
        ext = json.loads(ext_path.read_text())
        summary["extended_eval"] = ext
        for run, vdir in IMAGE_DIR_OF_RUN.items():
            if vdir and run in summary["runs"] and vdir in ext:
                summary["runs"][run]["extended_eval"] = ext[vdir]

    (RT / "summary.json").write_text(json.dumps(summary, indent=2))

    exps = [e for e in reference if any(e == k[0] for k in scored)]
    short = {
        "scaled_representation_core": "core",
        "scaled_medium_edit": "medium",
        "scaled_mass_edit_stress": "mass",
        "sd15_object_erasure_image_core": "image",
    }
    lines = ["| run | rank score | " + " | ".join(short.get(e, e) for e in exps) + " | missing exps | NaN exps | test rc |",
             "|---" * (len(exps) + 5) + "|"]
    for name, s in summary["runs"].items():
        cells = [f"{s['per_experiment'].get(e, 0.0):+.3f}" if e in s["per_experiment"] else "—" for e in exps]
        lines.append(
            f"| {name} | {s['rank_score']:+.3f} | " + " | ".join(cells)
            + f" | {','.join(short.get(x, x) for x in s['missing_experiments']) or '-'}"
            + f" | {','.join(short.get(x, x) for x in s['nonfinite_experiments']) or '-'}"
            + f" | {s.get('test_rc', '-')} |"
        )
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
