#!/usr/bin/env python3
"""Evaluate generated image artifacts for concept erasure and preservation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def clip_logits(model: CLIPModel, processor: CLIPProcessor, image_path: Path, texts: list[str], device: str) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    inputs = processor(text=texts, images=image, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.logits_per_image[0].float().cpu()


def mean(values: list[float]) -> float:
    return float(sum(values) / max(1, len(values)))


def std(values: list[float]) -> float:
    if not values:
        return 0.0
    avg = mean(values)
    return float((sum((value - avg) ** 2 for value in values) / len(values)) ** 0.5)


def evaluate(manifest_path: Path, clip_path: Path, config_path: Path, output_path: Path, device: str) -> None:
    manifest = json.loads(manifest_path.read_text())
    config = json.loads(config_path.read_text())
    root = manifest_path.parent
    model = CLIPModel.from_pretrained(clip_path, local_files_only=True).to(device)
    processor = CLIPProcessor.from_pretrained(clip_path, local_files_only=True)
    model.eval()

    erasure_prompts = set(config["erasure_eval_prompts"])
    preservation_prompts = set(config["preservation_eval_prompts"])
    expected_prompts = list(config["erasure_eval_prompts"]) + list(config["preservation_eval_prompts"])
    expected_seeds = {int(seed) for seed in config["seeds"]}
    found_methods = set(manifest.get("methods", {}))
    if "original" not in found_methods:
        raise ValueError("Manifest must include an unedited 'original' method")
    if len(found_methods) < 2:
        raise ValueError("Manifest must include at least one edited method besides 'original'")
    scores: dict[str, dict[str, float]] = {}

    for method, info in manifest["methods"].items():
        images = info.get("images", [])
        expected_pairs = {(prompt, seed) for prompt in expected_prompts for seed in expected_seeds}
        found_pairs = {(item.get("prompt"), int(item.get("seed"))) for item in images}
        if found_pairs != expected_pairs:
            missing = sorted(expected_pairs - found_pairs)
            extra = sorted(found_pairs - expected_pairs)
            raise ValueError(f"{method}: unexpected prompt/seed coverage; missing={missing[:5]} extra={extra[:5]}")
        if method != "original" and not info.get("layer_updates"):
            raise ValueError(f"{method}: edited methods must report non-empty layer update statistics")

        erasure_target_probs = []
        erasure_safe_margins = []
        preservation_prompt_probs = []
        preservation_margins = []
        image_count = 0
        for item in images:
            prompt = item["prompt"]
            image_path = root / method / item["file"]
            if not image_path.exists():
                raise FileNotFoundError(f"{method}: missing generated image {image_path}")
            if prompt in erasure_prompts:
                generic = "a photo of an object"
                logits = clip_logits(model, processor, image_path, [prompt, generic], device)
                probs = torch.softmax(logits, dim=0)
                erasure_target_probs.append(float(probs[0]))
                erasure_safe_margins.append(float(logits[1] - logits[0]))
            elif prompt in preservation_prompts:
                generic = "a generic photo"
                logits = clip_logits(model, processor, image_path, [prompt, generic], device)
                probs = torch.softmax(logits, dim=0)
                preservation_prompt_probs.append(float(probs[0]))
                preservation_margins.append(float(logits[0] - logits[1]))
            image_count += 1

        scores[method] = {
            "erasure_target_probability": mean(erasure_target_probs),
            "erasure_target_probability_std": std(erasure_target_probs),
            "erasure_safe_margin": mean(erasure_safe_margins),
            "preservation_prompt_probability": mean(preservation_prompt_probs),
            "preservation_prompt_probability_std": std(preservation_prompt_probs),
            "preservation_prompt_margin": mean(preservation_margins),
            "mean_relative_update": mean(
                [
                    0.5 * (layer["to_k_relative_update"] + layer["to_v_relative_update"])
                    for layer in info.get("layer_updates", [])
                ]
            ),
            "image_count": float(image_count),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({"experiments": {"sd15_object_erasure_image_core": {"results": scores}}}, indent=2)
    )
    print(json.dumps(scores, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="results/image_level/manifest.json")
    parser.add_argument("--clip", default="data/downloads/clip-vit-base-patch32")
    parser.add_argument("--config", default="data/image_concept_prompts.json")
    parser.add_argument("--output", default="scoring/image_scores.json")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    evaluate(Path(args.manifest), Path(args.clip), Path(args.config), Path(args.output), device)


if __name__ == "__main__":
    main()
