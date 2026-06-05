#!/usr/bin/env python3
"""Create a deterministic representation-space ACE benchmark.

The full paper evaluates Stable Diffusion images. This small benchmark keeps
the same computational object: cross-attention key/value projection matrices,
unsafe text representations, safe targets, and normal text representations.
It is designed so unsafe concepts overlap strongly with normal concepts,
making unconstrained closed-form editing damage preservation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def orthonormal_columns(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(rows, cols)))
    return q[:, :cols]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/representation_benchmark.json")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--out-dim", type=int, default=48)
    parser.add_argument("--normal-rank", type=int, default=44)
    parser.add_argument("--num-normal", type=int, default=96)
    parser.add_argument("--num-unsafe", type=int, default=18)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    d = args.dim
    o = args.out_dim
    r = args.normal_rank

    normal_basis = orthonormal_columns(rng, d, r)
    null_basis = orthonormal_columns(rng, d, d - r)
    # Re-orthogonalize null basis against normal basis.
    null_basis = null_basis - normal_basis @ (normal_basis.T @ null_basis)
    null_basis, _ = np.linalg.qr(null_basis)
    null_basis = null_basis[:, : d - r]

    t0 = normal_basis @ rng.normal(size=(r, args.num_normal))
    t0 += normal_basis @ (0.015 * rng.normal(size=(r, args.num_normal)))

    shared = normal_basis @ rng.normal(size=(r, args.num_unsafe))
    editable_coeff = rng.normal(size=(d - r, args.num_unsafe))
    editable = null_basis @ editable_coeff
    t1 = 0.82 * shared + 0.58 * editable

    # Safe concepts intentionally differ in both the normal and unsafe
    # components. This makes unconstrained closed-form editing face the same
    # erasure-vs-preservation conflict studied in the paper, while ACE can use
    # the editable null-space component to realize the core edit without moving
    # normal representations.
    safe_normal = normal_basis @ rng.normal(size=(r, args.num_unsafe))
    safe_editable_coeff = -0.35 * editable_coeff + 0.05 * rng.normal(size=editable_coeff.shape)
    safe_editable = null_basis @ safe_editable_coeff
    safe = 0.05 * safe_normal + 1.20 * safe_editable

    output_null_dim = min(d - r, max(4, o // 4))
    output_basis = orthonormal_columns(rng, o, o)
    output_normal_basis = output_basis[:, : o - output_null_dim]
    output_null_basis = output_basis[:, o - output_null_dim :]

    def make_projection_matrix() -> np.ndarray:
        normal_map = rng.normal(scale=1 / np.sqrt(d), size=(o - output_null_dim, r))
        null_map = rng.normal(scale=1 / np.sqrt(d), size=(output_null_dim, d - r))
        return (
            output_normal_basis @ normal_map @ normal_basis.T
            + output_null_basis @ null_map @ null_basis.T
        )

    wk = make_projection_matrix()
    wv = make_projection_matrix()

    payload = {
        "metadata": {
            "seed": args.seed,
            "dim": d,
            "out_dim": o,
            "normal_rank": r,
            "output_null_dim": output_null_dim,
            "num_normal": args.num_normal,
            "num_unsafe": args.num_unsafe,
            "description": "Scaled representation-space benchmark for ACE cross-attention editing.",
        },
        "Wk": wk.tolist(),
        "Wv": wv.tolist(),
        "T0": t0.tolist(),
        "T1": t1.tolist(),
        "S": safe.tolist(),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
