#!/usr/bin/env python3
"""Traditional closed-form concept editing baseline from Eq. 4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_matrix(data: dict, key: str) -> np.ndarray:
    return np.asarray(data[key], dtype=np.float64)


def uce_update(w: np.ndarray, t1: np.ndarray, t0: np.ndarray, target: np.ndarray, preserve_weight: float, ridge: float) -> np.ndarray:
    gram = t1 @ t1.T + preserve_weight * (t0 @ t0.T) + ridge * np.eye(t1.shape[0])
    delta = (target - w @ t1) @ t1.T @ np.linalg.pinv(gram)
    return w + delta


def edit_uce(data: dict, preserve_weight: float, ridge: float) -> dict:
    wk = load_matrix(data, "Wk")
    wv = load_matrix(data, "Wv")
    t0 = load_matrix(data, "T0")
    t1 = load_matrix(data, "T1")
    safe = load_matrix(data, "S")

    wk_new = uce_update(wk, t1, t0, wk @ safe, preserve_weight, ridge)
    wv_new = uce_update(wv, t1, t0, wv @ safe, preserve_weight, ridge)

    return {
        "method": "uce",
        "metadata": data.get("metadata", {}),
        "Wk_original": wk.tolist(),
        "Wv_original": wv.tolist(),
        "Wk": wk_new.tolist(),
        "Wv": wv_new.tolist(),
        "key_target": (wk @ safe).tolist(),
        "value_target": (wv @ safe).tolist(),
        "T0": t0.tolist(),
        "T1": t1.tolist(),
        "S": safe.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/representation_benchmark.json")
    parser.add_argument("--output", default="results/uce_representation.json")
    parser.add_argument("--preserve-weight", type=float, default=1.0)
    parser.add_argument("--ridge", type=float, default=1e-5)
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text())
    edited = edit_uce(data, preserve_weight=args.preserve_weight, ridge=args.ridge)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(edited, indent=2))


if __name__ == "__main__":
    main()
