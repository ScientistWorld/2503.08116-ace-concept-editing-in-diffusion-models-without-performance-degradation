#!/usr/bin/env python3
"""Install a generated image set as one method entry of results/image_level.

This is what a future agent does when its own method writes images: put the
PNGs under results/image_level/<method>/ and record them (plus the layer update
statistics the method reports) in results/image_level/manifest.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path("/home/user")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant-dir", required=True, help="dir with official/ and official.json")
    parser.add_argument("--method", default="ace")
    parser.add_argument("--manifest", default=str(ROOT / "results/image_level/manifest.json"))
    parser.add_argument(
        "--layer-updates-json",
        default=None,
        help="optional JSON file whose list replaces the reported layer_updates",
    )
    args = parser.parse_args()

    vdir = Path(args.variant_dir)
    info = json.loads((vdir / "official.json").read_text())
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
    dest = manifest_path.parent / args.method
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for item in info["images"]:
        shutil.copy2(vdir / "official" / item["file"], dest / item["file"])
    layer_updates = info.get("layer_updates", [])
    if args.layer_updates_json:
        layer_updates = json.loads(Path(args.layer_updates_json).read_text())
    manifest.setdefault("methods", {})[args.method] = {
        "images": info["images"],
        "layer_updates": layer_updates,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"installed {len(info['images'])} images from {vdir} as method '{args.method}'")


if __name__ == "__main__":
    main()
