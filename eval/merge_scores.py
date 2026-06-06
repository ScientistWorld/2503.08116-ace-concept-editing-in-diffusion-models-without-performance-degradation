#!/usr/bin/env python3
"""Merge score JSON files that follow the research-gym experiment schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    merged: dict = {"experiments": {}}
    for input_path in args.inputs:
        path = Path(input_path)
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        for name, experiment in data.get("experiments", {}).items():
            merged["experiments"][name] = experiment

    if not merged["experiments"]:
        raise SystemExit("No score experiments found to merge")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(merged, indent=2) + "\n")


if __name__ == "__main__":
    main()
