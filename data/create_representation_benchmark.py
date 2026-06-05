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
    t0 += 0.015 * rng.normal(size=t0.shape)

    shared = normal_basis @ rng.normal(size=(r, args.num_unsafe))
    editable = null_basis @ rng.normal(size=(d - r, args.num_unsafe))
    t1 = 0.82 * shared + 0.58 * editable

    # Safe targets retain the normal-language component but remove most of the
    # unsafe null-space component, mirroring "unsafe concept -> safe concept".
    safe = 0.82 * shared - 0.08 * editable

    wk = rng.normal(scale=1 / np.sqrt(d), size=(o, d))
    wv = rng.normal(scale=1 / np.sqrt(d), size=(o, d))

    payload = {
        "metadata": {
            "seed": args.seed,
            "dim": d,
            "out_dim": o,
            "normal_rank": r,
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
