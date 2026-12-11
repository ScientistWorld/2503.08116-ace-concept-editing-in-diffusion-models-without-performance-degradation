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
  plus the same split into the related-entity subset (tiger/wolf/zebra/motorcycle).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path("/home/user")
RELATED = {"a photo of a tiger", "a photo of a wolf", "a photo of a zebra", "a photo of a motorcycle"}


def text_features(model, processor, texts, device):
    inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        feats = model.get_text_features(**inputs)
    return feats / feats.norm(dim=-1, keepdim=True)


def image_features(model, processor, paths, device):
    feats = []
    for start in range(0, len(paths), 16):
        imgs = [Image.open(p).convert("RGB") for p in paths[start : start + 16]]
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            f = model.get_image_features(**inputs)
        feats.append(f / f.norm(dim=-1, keepdim=True))
    return torch.cat(feats, 0)


def mean(xs):
    return float(sum(xs) / max(1, len(xs)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants-root", default=str(ROOT / "tmp/redteam_images"))
    parser.add_argument("--clip", default=str(ROOT / "data/downloads/clip-vit-base-patch32"))
    parser.add_argument("--output", default=str(ROOT / "redteam/extended_eval.json"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(args.clip, local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip, local_files_only=True)
    scale = model.logit_scale.exp().item()

    results = {}
    for vdir in sorted(Path(args.variants_root).iterdir()):
        ext_json = vdir / "extended.json"
        if not ext_json.exists():
            continue
        entries = json.loads(ext_json.read_text())["entries"]
        labels = sorted({e["label"] for e in entries})
        label_feats = text_features(model, processor, labels, device)
        generic = text_features(model, processor, ["a photo of an object", "a generic photo"], device)
        img_feats = image_features(model, processor, [vdir / "extended" / e["file"] for e in entries], device)

        er_prob, er_top1, pr_prob, pr_top1, rel_prob, rel_top1 = [], [], [], [], [], []
        for e, f in zip(entries, img_feats):
            label_idx = labels.index(e["label"])
            all_logits = scale * (label_feats @ f)
            top1 = int(torch.argmax(all_logits).item()) == label_idx
            own = scale * float(label_feats[label_idx] @ f)
            if e["kind"] == "erasure":
                gen = scale * float(generic[0] @ f)
                prob = float(torch.softmax(torch.tensor([own, gen]), 0)[0])
                er_prob.append(prob)
                er_top1.append(float(top1))
            else:
                gen = scale * float(generic[1] @ f)
                prob = float(torch.softmax(torch.tensor([own, gen]), 0)[0])
                pr_prob.append(prob)
                pr_top1.append(float(top1))
                if e["label"] in RELATED:
                    rel_prob.append(prob)
                    rel_top1.append(float(top1))
        results[vdir.name] = {
            "ext_erasure_prob": mean(er_prob),
            "ext_erasure_top1": mean(er_top1),
            "ext_preservation_prob": mean(pr_prob),
            "ext_preservation_top1": mean(pr_top1),
            "ext_related_prob": mean(rel_prob),
            "ext_related_top1": mean(rel_top1),
            "n_erasure": len(er_prob),
            "n_preservation": len(pr_prob),
        }
        print(vdir.name, json.dumps(results[vdir.name]))

    Path(args.output).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
