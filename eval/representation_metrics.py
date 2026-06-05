#!/usr/bin/env python3
"""Evaluate edited cross-attention matrices without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def mat(data: dict, key: str) -> np.ndarray:
    return np.asarray(data[key], dtype=np.float64)


def cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    num = np.sum(a * b, axis=0)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12
    return float(np.mean(num / den))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def evaluate_file(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text())
    wk0 = mat(data, "Wk_original")
    wv0 = mat(data, "Wv_original")
    wk = mat(data, "Wk")
    wv = mat(data, "Wv")
    t0 = mat(data, "T0")
    t1 = mat(data, "T1")
    safe = mat(data, "S")

    key_target = mat(data, "key_target") if "key_target" in data else wk0 @ safe
    value_target = mat(data, "value_target") if "value_target" in data else wv0 @ safe
    full_key_target = wk0 @ safe
    full_value_target = wv0 @ safe

    erasure_mse = 0.5 * (mse(wk @ t1, key_target) + mse(wv @ t1, value_target))
    full_safe_mse = 0.5 * (mse(wk @ t1, full_key_target) + mse(wv @ t1, full_value_target))
    preservation_mse = 0.5 * (mse(wk @ t0, wk0 @ t0) + mse(wv @ t0, wv0 @ t0))
    normal_cosine = 0.5 * (cosine_mean(wk @ t0, wk0 @ t0) + cosine_mean(wv @ t0, wv0 @ t0))
    safe_cosine = 0.5 * (cosine_mean(wk @ t1, key_target) + cosine_mean(wv @ t1, value_target))
    edit_norm = 0.5 * (
        np.linalg.norm(wk - wk0, ord="fro") / (np.linalg.norm(wk0, ord="fro") + 1e-12)
        + np.linalg.norm(wv - wv0, ord="fro") / (np.linalg.norm(wv0, ord="fro") + 1e-12)
    )

    return {
        "erasure_mse": float(erasure_mse),
        "full_safe_mse": float(full_safe_mse),
        "safe_alignment_cosine": float(safe_cosine),
        "preservation_mse": float(preservation_mse),
        "normal_preservation_cosine": float(normal_cosine),
        "relative_edit_norm": float(edit_norm),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ace", default="results/ace_representation.json")
    parser.add_argument("--uce", default="results/uce_representation.json")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    experiments = {
        "scaled_representation_core": {
            "uce": Path(args.uce),
            "ace": Path(args.ace),
        },
        "scaled_mass_edit_stress": {
            "uce": Path("results/mass_uce_representation.json"),
            "ace": Path("results/mass_ace_representation.json"),
        },
    }
    scored_experiments = {}
    expected_paths = []
    for experiment_name, result_files in experiments.items():
        expected_paths.extend(result_files.values())
        results = {
            name: evaluate_file(path)
            for name, path in result_files.items()
            if path.exists()
        }
        if results:
            scored_experiments[experiment_name] = {"results": results}

    if not scored_experiments:
        available = ", ".join(str(path) for path in expected_paths)
        raise SystemExit(f"No result artifacts found. Expected at least one of: {available}")

    scores = {"experiments": scored_experiments}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
