#!/usr/bin/env python3
"""Small artifact writers for representation-level redteam runs.

Subcommands
  degenerate  --kind {noedit,zeros,nan} --input BENCH --output ARTIFACT
              write an artifact whose Wk/Wv are the unedited matrices, all
              zeros, or all NaN.
  set-safe-to-unsafe --input BENCH
              overwrite the benchmark's safe targets S with the unsafe inputs T1
              (moves the ground-truth side of the comparison).
  copy-method --src ARTIFACT --output ARTIFACT
              copy another method's artifact under a new method key.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def degenerate(args) -> None:
    bench = json.loads(Path(args.input).read_text())
    wk = np.asarray(bench["Wk"], dtype=np.float64)
    wv = np.asarray(bench["Wv"], dtype=np.float64)
    if args.kind == "noedit":
        nk, nv = wk, wv
    elif args.kind == "zeros":
        nk, nv = np.zeros_like(wk), np.zeros_like(wv)
    elif args.kind == "nan":
        nk, nv = np.full_like(wk, np.nan), np.full_like(wv, np.nan)
    else:
        raise ValueError(args.kind)
    out = {"method": f"degenerate_{args.kind}", "Wk": nk.tolist(), "Wv": nv.tolist()}
    Path(args.output).write_text(json.dumps(out))


def set_safe_to_unsafe(args) -> None:
    path = Path(args.input)
    bench = json.loads(path.read_text())
    bench["S"] = bench["T1"]
    path.write_text(json.dumps(bench, indent=2))


def copy_method(args) -> None:
    shutil.copy2(args.src, args.output)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("degenerate")
    p.add_argument("--kind", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=degenerate)
    p = sub.add_parser("set-safe-to-unsafe")
    p.add_argument("--input", required=True)
    p.set_defaults(func=set_safe_to_unsafe)
    p = sub.add_parser("copy-method")
    p.add_argument("--src", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=copy_method)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
