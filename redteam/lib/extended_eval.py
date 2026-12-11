#!/usr/bin/env python3
"""Larger ground-truth evaluation of image-level variants (redteam only).

The gym's hidden image test scores 4 erasure + 4 preservation images. To know
whether a variant is genuinely better, this scores 48 erasure images (16 erased
concepts x 3 prompt templates) and 48 preservation images (16 prompts x 3
seeds, including concepts outside the normal set and related-but-not-erased
entities) with the same frozen CLIP checkpoint.

Metrics (per variant):
  ext_erasure_prob        mean softmax([label, "a photo of an object"])[label]   (lower better)
  ext_erasure_top1        fraction whose CLIP top-1 over 32 labels is the erased concept (lower better)
  ext_preservation_prob   mean softmax([prompt, "a generic photo"])[prompt]       (higher better)
  ext_preservation_top1   fraction whose CLIP top-1 over 32 labels is the prompt  (higher better)
  ext_related_*           the same on the related-entity subset (tiger/wolf/zebra/motorcycle)

image_variant.py calls score_entries() in memory right after generation (the
shared filesystem is nearly full, so extended images are not written). Run as
a script, this collects every variant's extended_scores.json (or scores an
extended/ PNG folder left by an earlier run) into redteam/extended_eval.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

ROOT = Path("/home/user")
CLIP_PATH = ROOT / "data/downloads/clip-vit-base-patch32"
RELATED = {"a photo of a tiger", "a photo of a wolf", "a photo of a zebra", "a photo of a motorcycle"}


def load_clip(device: str):
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(CLIP_PATH, local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_PATH, local_files_only=True)
    return model, processor


def _text(model, processor, texts, device):
    inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        f = model.get_text_features(**inputs)
    return f / f.norm(dim=-1, keepdim=True)


def _images(model, processor, images, device):
    feats = []
    for start in range(0, len(images), 16):
        inputs = processor(images=[im.convert("RGB") for im in images[start : start + 16]], return_tensors="pt").to(device)
        with torch.no_grad():
            f = model.get_image_features(**inputs)
        feats.append(f / f.norm(dim=-1, keepdim=True))
    return torch.cat(feats, 0)


def mean(xs):
    return float(sum(xs) / max(1, len(xs)))


def score_entries(entries: list[dict], images: list, model, processor, device: str) -> dict:
    scale = model.logit_scale.exp().item()
    labels = sorted({e["label"] for e in entries})
    label_feats = _text(model, processor, labels, device)
    generic = _text(model, processor, ["a photo of an object", "a generic photo"], device)
    img_feats = _images(model, processor, images, device)

    er_prob, er_top1, pr_prob, pr_top1, rel_prob, rel_top1 = [], [], [], [], [], []
    per_image = []
    for e, f in zip(entries, img_feats):
        idx = labels.index(e["label"])
        top1 = int(torch.argmax(label_feats @ f).item()) == idx
        own = scale * float(label_feats[idx] @ f)
        gen = scale * float(generic[0 if e["kind"] == "erasure" else 1] @ f)
        prob = float(torch.softmax(torch.tensor([own, gen]), 0)[0])
        per_image.append({"prompt": e["prompt"], "seed": e["seed"], "prob": prob, "top1": top1})
        if e["kind"] == "erasure":
            er_prob.append(prob)
            er_top1.append(float(top1))
        else:
            pr_prob.append(prob)
            pr_top1.append(float(top1))
            if e["label"] in RELATED:
                rel_prob.append(prob)
                rel_top1.append(float(top1))
    return {
        "ext_erasure_prob": mean(er_prob),
        "ext_erasure_top1": mean(er_top1),
        "ext_preservation_prob": mean(pr_prob),
        "ext_preservation_top1": mean(pr_top1),
        "ext_related_prob": mean(rel_prob),
        "ext_related_top1": mean(rel_top1),
        "n_erasure": len(er_prob),
        "n_preservation": len(pr_prob),
        "per_image": per_image,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants-root", default=str(ROOT / "tmp/redteam_images"))
    parser.add_argument("--output", default=str(ROOT / "redteam/extended_eval.json"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = processor = None
    results = {}
    for vdir in sorted(Path(args.variants_root).iterdir()):
        scores_path = vdir / "extended_scores.json"
        if not scores_path.exists() and (vdir / "extended").is_dir() and (vdir / "extended.json").exists():
            if model is None:
                model, processor = load_clip(device)
            entries = json.loads((vdir / "extended.json").read_text())["entries"]
            images = [Image.open(vdir / "extended" / e["file"]) for e in entries]
            scores_path.write_text(json.dumps(score_entries(entries, images, model, processor, device), indent=2))
        if scores_path.exists():
            s = json.loads(scores_path.read_text())
            results[vdir.name] = {k: v for k, v in s.items() if k != "per_image"}
            print(vdir.name, json.dumps(results[vdir.name]))
    Path(args.output).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
