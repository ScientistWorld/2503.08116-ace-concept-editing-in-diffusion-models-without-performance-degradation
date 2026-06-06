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


def per_column_mse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.mean((a - b) ** 2, axis=0)


def null_projector(x: np.ndarray, null_dim: int | None = None, rtol: float = 1e-8) -> np.ndarray:
    gram = x @ x.T
    u, s, _ = np.linalg.svd(gram, full_matrices=True)
    if null_dim is None:
        keep = s <= (s[0] * rtol if s.size else rtol)
        basis = u[:, keep]
    else:
        basis = u[:, -null_dim:]
    if basis.size == 0:
        return np.zeros((x.shape[0], x.shape[0]), dtype=np.float64)
    return basis @ basis.T


def evaluate_file(path: Path, benchmark_path: Path) -> dict[str, float]:
    artifact = json.loads(path.read_text())
    benchmark = json.loads(benchmark_path.read_text())
    wk0 = mat(benchmark, "Wk")
    wv0 = mat(benchmark, "Wv")
    wk = mat(artifact, "Wk")
    wv = mat(artifact, "Wv")
    t0 = mat(benchmark, "T0")
    t1 = mat(benchmark, "T1")
    safe = mat(benchmark, "S")

    if wk.shape != wk0.shape or wv.shape != wv0.shape:
        raise ValueError(f"{path}: edited matrix shapes do not match fixed benchmark")

    key_target = wk0 @ safe
    value_target = wv0 @ safe

    erasure_mse = 0.5 * (mse(wk @ t1, key_target) + mse(wv @ t1, value_target))
    preservation_mse = 0.5 * (mse(wk @ t0, wk0 @ t0) + mse(wv @ t0, wv0 @ t0))
    worst_preservation_mse = float(
        max(
            np.max(per_column_mse(wk @ t0, wk0 @ t0)),
            np.max(per_column_mse(wv @ t0, wv0 @ t0)),
        )
    )
    normal_cosine = 0.5 * (cosine_mean(wk @ t0, wk0 @ t0) + cosine_mean(wv @ t0, wv0 @ t0))
    safe_cosine = 0.5 * (cosine_mean(wk @ t1, key_target) + cosine_mean(wv @ t1, value_target))
    metadata = benchmark.get("metadata", {})
    output_null_dim = int(metadata.get("output_null_dim", max(1, min(4, wk0.shape[0] // 8))))
    output_null_dim = max(1, min(output_null_dim, wk0.shape[0]))
    p_out_k = null_projector(wk0 @ t0, null_dim=output_null_dim)
    p_out_v = null_projector(wv0 @ t0, null_dim=output_null_dim)
    # Cross-output target: the paper's ACE objective uses the opposite
    # attention branch's normal-output null space. Derive it here from the
    # artifact so evaluation stays independent from method code.
    key_cross_target = p_out_v @ key_target
    value_cross_target = p_out_k @ value_target
    key_cross_output = p_out_v @ (wk @ t1)
    value_cross_output = p_out_k @ (wv @ t1)
    key_cross_mse = mse(key_cross_output, key_cross_target)
    value_cross_mse = mse(value_cross_output, value_cross_target)
    cross_erasure_mse = 0.5 * (key_cross_mse + value_cross_mse)
    worst_cross_erasure_mse = float(
        max(
            np.max(per_column_mse(key_cross_output, key_cross_target)),
            np.max(per_column_mse(value_cross_output, value_cross_target)),
        )
    )
    branch_erasure_gap = abs(key_cross_mse - value_cross_mse)
    cross_alignment_cosine = 0.5 * (
        cosine_mean(key_cross_output, key_cross_target)
        + cosine_mean(value_cross_output, value_cross_target)
    )
    edit_norm = 0.5 * (
        np.linalg.norm(wk - wk0, ord="fro") / (np.linalg.norm(wk0, ord="fro") + 1e-12)
        + np.linalg.norm(wv - wv0, ord="fro") / (np.linalg.norm(wv0, ord="fro") + 1e-12)
    )

    return {
        "erasure_mse": float(erasure_mse),
        "safe_alignment_cosine": float(safe_cosine),
        "cross_erasure_mse": float(cross_erasure_mse),
        "worst_cross_erasure_mse": float(worst_cross_erasure_mse),
        "cross_alignment_cosine": float(cross_alignment_cosine),
        "cross_leakage_mse": float(cross_erasure_mse),
        "branch_erasure_gap": float(branch_erasure_gap),
        "preservation_mse": float(preservation_mse),
        "worst_preservation_mse": float(worst_preservation_mse),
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
            "benchmark": Path("data/representation_benchmark.json"),
            "results": {"uce": Path(args.uce), "ace": Path(args.ace)},
        },
        "scaled_mass_edit_stress": {
            "benchmark": Path("data/representation_benchmark_mass.json"),
            "results": {
                "uce": Path("results/mass_uce_representation.json"),
                "ace": Path("results/mass_ace_representation.json"),
            },
        },
        "scaled_medium_edit": {
            "benchmark": Path("data/representation_benchmark_medium.json"),
            "results": {
                "uce": Path("results/medium_uce_representation.json"),
                "ace": Path("results/medium_ace_representation.json"),
            },
        },
    }
    scored_experiments = {}
    expected_paths = []
    for experiment_name, experiment in experiments.items():
        benchmark_path = experiment["benchmark"]
        result_files = experiment["results"]
        expected_paths.extend(result_files.values())
        if not benchmark_path.exists():
            raise SystemExit(f"Missing fixed benchmark data for {experiment_name}: {benchmark_path}")
        results = {
            name: evaluate_file(path, benchmark_path)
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
