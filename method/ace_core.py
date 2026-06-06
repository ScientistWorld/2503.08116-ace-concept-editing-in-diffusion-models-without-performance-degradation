#!/usr/bin/env python3
"""Closed-form ACE editing for cross-attention projection matrices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_matrix(data: dict, key: str) -> np.ndarray:
    return np.asarray(data[key], dtype=np.float64)


def null_projector(x: np.ndarray, null_dim: int | None = None, rtol: float = 1e-8) -> np.ndarray:
    """Project onto the left null space of column matrix x.

    ACE uses the null space of normal text representations. For column-oriented
    representations, this is the eigenspace of x x^T with smallest singular
    values. Passing null_dim reproduces the paper's fixed projection dimension.
    """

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


def ace_update(
    w: np.ndarray,
    t1: np.ndarray,
    target: np.ndarray,
    input_projector: np.ndarray,
    ridge: float,
) -> np.ndarray:
    """Apply the ACE closed-form projected update.

    ACE optimizes an unconstrained perturbation hat(Delta) against projected
    edited concepts P T1, then applies the actual model update as
    hat(Delta) P. The final postmultiplication is what guarantees
    Delta T0 = hat(Delta) P T0 = 0 for normal concepts in Eq. 6.
    """

    residual = target - w @ t1
    projected_t1 = input_projector @ t1
    gram = projected_t1 @ projected_t1.T + ridge * np.eye(projected_t1.shape[0])
    hat_delta = residual @ projected_t1.T @ np.linalg.pinv(gram)
    delta = hat_delta @ input_projector
    return w + delta


def edit_ace(data: dict, null_dim: int | None, ridge: float, target_mode: str) -> dict:
    wk = load_matrix(data, "Wk")
    wv = load_matrix(data, "Wv")
    t0 = load_matrix(data, "T0")
    t1 = load_matrix(data, "T1")
    safe = load_matrix(data, "S")
    metadata = data.get("metadata", {})
    output_null_dim = int(metadata.get("output_null_dim", max(1, min(4, wk.shape[0] // 8))))

    p_in = null_projector(t0, null_dim=null_dim)
    p_out_k = null_projector(wk @ t0, null_dim=output_null_dim)
    p_out_v = null_projector(wv @ t0, null_dim=output_null_dim)

    if target_mode == "full":
        key_target = wk @ safe
        value_target = wv @ safe
    elif target_mode == "cross_projected":
        # Cross null-space projection: key targets are projected away from the
        # value-normal subspace, and value targets away from the key-normal subspace.
        key_target = p_out_v @ (wk @ safe)
        value_target = p_out_k @ (wv @ safe)
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")

    wk_new = ace_update(wk, t1, key_target, p_in, ridge)
    wv_new = ace_update(wv, t1, value_target, p_in, ridge)

    return {
        "method": "ace",
        "metadata": {**metadata, "target_mode": target_mode},
        "Wk_original": wk.tolist(),
        "Wv_original": wv.tolist(),
        "Wk": wk_new.tolist(),
        "Wv": wv_new.tolist(),
        "key_target": key_target.tolist(),
        "value_target": value_target.tolist(),
        "T0": t0.tolist(),
        "T1": t1.tolist(),
        "S": safe.tolist(),
        "P_input": p_in.tolist(),
        "P_out_k": p_out_k.tolist(),
        "P_out_v": p_out_v.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/representation_benchmark.json")
    parser.add_argument("--output", default="results/ace_representation.json")
    parser.add_argument("--null-dim", type=int, default=20)
    parser.add_argument("--ridge", type=float, default=1e-5)
    parser.add_argument(
        "--target-mode",
        choices=["full", "cross_projected"],
        default="cross_projected",
        help="Use full safe targets or optional cross-output projected targets.",
    )
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text())
    edited = edit_ace(data, null_dim=args.null_dim, ridge=args.ridge, target_mode=args.target_mode)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(edited, indent=2))


if __name__ == "__main__":
    main()
