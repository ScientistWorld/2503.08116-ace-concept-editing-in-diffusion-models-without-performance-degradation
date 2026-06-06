#!/usr/bin/env python3
"""Held-out test-slice scorer for representation-space editing artifacts.

The test pass scores the same method keys observed in scores_train.json on the
complementary deterministic half of each artifact. It reads method-produced
artifacts only; no method code is imported or executed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


EXPERIMENTS = {
    "scaled_representation_core": {
        "prefix": "",
        "benchmark": Path("data/representation_benchmark.json"),
    },
    "scaled_mass_edit_stress": {
        "prefix": "mass_",
        "benchmark": Path("data/representation_benchmark_mass.json"),
    },
    "scaled_medium_edit": {
        "prefix": "medium_",
        "benchmark": Path("data/representation_benchmark_medium.json"),
    },
}
IMAGE_EXPERIMENT = "sd15_object_erasure_image_core"
SLICE = "test"
NORMAL_SPLIT_SEED = 581903
UNSAFE_SPLIT_SEED = 734917
IMAGE_PROMPT_SPLIT_SEED = 917531


def mat(data: dict, key: str) -> np.ndarray:
    return np.asarray(data[key], dtype=np.float64)


def cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    num = np.sum(a * b, axis=0)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12
    return float(np.mean(num / den))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def column_mse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.mean((a - b) ** 2, axis=0)


def null_projector(x: np.ndarray, null_dim: int | None = None, rtol: float = 1e-8) -> np.ndarray:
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


def split_columns(array: np.ndarray, seed: int, slice_name: str) -> np.ndarray:
    if array.ndim != 2:
        raise ValueError("expected a 2D array to split by columns")
    ncols = array.shape[1]
    if ncols < 2:
        return array
    order = sorted(
        range(ncols),
        key=lambda i: hashlib.sha256(f"{seed}:{i}".encode("ascii")).digest(),
    )
    midpoint = ncols // 2
    selected = order[:midpoint] if slice_name == "train" else order[midpoint:]
    return array[:, np.sort(selected)]


def split_payload(artifact: dict, benchmark: dict) -> dict:
    sliced = dict(benchmark)
    sliced["Wk_original"] = benchmark["Wk"]
    sliced["Wv_original"] = benchmark["Wv"]
    sliced["Wk"] = artifact["Wk"]
    sliced["Wv"] = artifact["Wv"]
    unsafe_keys = ("T1", "S")
    normal_keys = ("T0",)
    for key in unsafe_keys:
        if key in sliced:
            sliced[key] = split_columns(mat(sliced, key), UNSAFE_SPLIT_SEED, SLICE).tolist()
    for key in normal_keys:
        if key in sliced:
            sliced[key] = split_columns(mat(sliced, key), NORMAL_SPLIT_SEED, SLICE).tolist()
    metadata = dict(benchmark.get("metadata", {}))
    metadata["slice"] = SLICE
    metadata["split_style"] = "hidden_hash_probe_partition"
    sliced["metadata"] = metadata
    return sliced


def evaluate_payload(data: dict) -> dict[str, float]:
    wk0 = mat(data, "Wk_original")
    wv0 = mat(data, "Wv_original")
    wk = mat(data, "Wk")
    wv = mat(data, "Wv")
    t0 = mat(data, "T0")
    t1 = mat(data, "T1")
    safe = mat(data, "S")

    key_target = wk0 @ safe
    value_target = wv0 @ safe

    key_erasure_mse = mse(wk @ t1, key_target)
    value_erasure_mse = mse(wv @ t1, value_target)
    erasure_mse = 0.5 * (key_erasure_mse + value_erasure_mse)
    key_preservation_columns = column_mse(wk @ t0, wk0 @ t0)
    value_preservation_columns = column_mse(wv @ t0, wv0 @ t0)
    preservation_columns = 0.5 * (key_preservation_columns + value_preservation_columns)
    preservation_mse = float(np.mean(preservation_columns))
    normal_cosine = 0.5 * (cosine_mean(wk @ t0, wk0 @ t0) + cosine_mean(wv @ t0, wv0 @ t0))
    safe_cosine = 0.5 * (cosine_mean(wk @ t1, key_target) + cosine_mean(wv @ t1, value_target))
    metadata = data.get("metadata", {})
    output_null_dim = int(metadata.get("output_null_dim", max(1, min(4, wk0.shape[0] // 8))))
    output_null_dim = max(1, min(output_null_dim, wk0.shape[0]))
    p_out_k = null_projector(wk0 @ t0, null_dim=output_null_dim)
    p_out_v = null_projector(wv0 @ t0, null_dim=output_null_dim)
    key_cross_target = p_out_v @ key_target
    value_cross_target = p_out_k @ value_target
    key_cross_output = p_out_v @ (wk @ t1)
    value_cross_output = p_out_k @ (wv @ t1)
    key_cross_columns = column_mse(key_cross_output, key_cross_target)
    value_cross_columns = column_mse(value_cross_output, value_cross_target)
    cross_columns = 0.5 * (key_cross_columns + value_cross_columns)
    key_cross_erasure_mse = float(np.mean(key_cross_columns))
    value_cross_erasure_mse = float(np.mean(value_cross_columns))
    cross_erasure_mse = 0.5 * (key_cross_erasure_mse + value_cross_erasure_mse)
    cross_alignment_cosine = 0.5 * (
        cosine_mean(key_cross_output, key_cross_target)
        + cosine_mean(value_cross_output, value_cross_target)
    )
    edit_norm = 0.5 * (
        np.linalg.norm(wk - wk0, ord="fro") / (np.linalg.norm(wk0, ord="fro") + 1e-12)
        + np.linalg.norm(wv - wv0, ord="fro") / (np.linalg.norm(wv0, ord="fro") + 1e-12)
    )

    return {
        "erasure_mse": float(erasure_mse),
        "safe_alignment_cosine": float(safe_cosine),
        "cross_erasure_mse": float(cross_erasure_mse),
        "worst_cross_erasure_mse": float(np.max(cross_columns)),
        "cross_alignment_cosine": float(cross_alignment_cosine),
        "cross_leakage_mse": float(cross_erasure_mse),
        "branch_erasure_gap": float(abs(key_cross_erasure_mse - value_cross_erasure_mse)),
        "preservation_mse": float(preservation_mse),
        "worst_preservation_mse": float(np.max(preservation_columns)),
        "normal_preservation_cosine": float(normal_cosine),
        "relative_edit_norm": float(edit_norm),
    }


def evaluate_file(path: Path, benchmark_path: Path) -> dict[str, float]:
    artifact = json.loads(path.read_text())
    benchmark = json.loads(benchmark_path.read_text())
    if mat(artifact, "Wk").shape != mat(benchmark, "Wk").shape:
        raise ValueError(f"{path}: edited Wk shape does not match fixed benchmark")
    if mat(artifact, "Wv").shape != mat(benchmark, "Wv").shape:
        raise ValueError(f"{path}: edited Wv shape does not match fixed benchmark")
    return evaluate_payload(split_payload(artifact, benchmark))


def artifact_path(results_dir: Path, prefix: str, method_name: str) -> Path:
    return results_dir / f"{prefix}{method_name}_representation.json"


def discover_methods(results_dir: Path, prefix: str) -> list[str]:
    methods = []
    suffix = "_representation"
    reserved_prefixes = tuple(
        config["prefix"] for config in EXPERIMENTS.values() if config["prefix"]
    )
    for path in sorted(results_dir.glob(f"{prefix}*_representation.json")):
        stem = path.stem
        if not stem.endswith(suffix):
            continue
        base = stem[: -len(suffix)]
        if prefix:
            if base.startswith(prefix):
                methods.append(base[len(prefix) :])
        elif not base.startswith(reserved_prefixes):
            methods.append(base)
    return methods


def mean(values: list[float]) -> float:
    return float(sum(values) / max(1, len(values)))


def split_values(values: list, seed: int, slice_name: str) -> list:
    if len(values) < 2:
        return list(values)
    order = sorted(
        range(len(values)),
        key=lambda i: hashlib.sha256(f"{seed}:{i}".encode("ascii")).digest(),
    )
    midpoint = len(values) // 2
    selected = order[:midpoint] if slice_name == "train" else order[midpoint:]
    return [values[i] for i in sorted(selected)]


def clip_logits(model, processor, image_path: Path, texts: list[str], device: str):
    from PIL import Image
    import torch

    image = Image.open(image_path).convert("RGB")
    inputs = processor(text=texts, images=image, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.logits_per_image[0].float().cpu()


def selected_image_prompts(config: dict) -> tuple[set[str], set[str]]:
    erasure = set(split_values(config["erasure_eval_prompts"], IMAGE_PROMPT_SPLIT_SEED, SLICE))
    preservation = set(
        split_values(config["preservation_eval_prompts"], IMAGE_PROMPT_SPLIT_SEED + 1, SLICE)
    )
    return erasure, preservation


def evaluate_image_method(
    method: str,
    info: dict,
    root: Path,
    config: dict,
    model,
    processor,
    device: str,
) -> dict[str, float]:
    import torch

    erasure_prompts, preservation_prompts = selected_image_prompts(config)
    selected_prompts = erasure_prompts | preservation_prompts
    expected_seeds = {int(seed) for seed in config["seeds"]}
    expected_pairs = {(prompt, seed) for prompt in selected_prompts for seed in expected_seeds}
    images = info.get("images", [])
    found_pairs = {
        (item.get("prompt"), int(item.get("seed")))
        for item in images
        if item.get("prompt") in selected_prompts
    }
    if found_pairs != expected_pairs:
        missing = sorted(expected_pairs - found_pairs)
        extra = sorted(found_pairs - expected_pairs)
        raise ValueError(f"{method}: unexpected test image coverage; missing={missing[:5]} extra={extra[:5]}")
    if method != "original" and not info.get("layer_updates"):
        raise ValueError(f"{method}: edited methods must report non-empty layer update statistics")

    erasure_target_probs: list[float] = []
    erasure_safe_margins: list[float] = []
    preservation_prompt_probs: list[float] = []
    preservation_margins: list[float] = []
    image_count = 0
    for item in images:
        prompt = item["prompt"]
        if prompt not in selected_prompts:
            continue
        seed = int(item["seed"])
        if seed not in expected_seeds:
            continue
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

    return {
        "erasure_target_probability": mean(erasure_target_probs),
        "erasure_target_probability_std": float(np.std(erasure_target_probs)),
        "erasure_safe_margin": mean(erasure_safe_margins),
        "preservation_prompt_probability": mean(preservation_prompt_probs),
        "preservation_prompt_probability_std": float(np.std(preservation_prompt_probs)),
        "preservation_prompt_margin": mean(preservation_margins),
        "mean_relative_update": mean(
            [
                0.5 * (layer["to_k_relative_update"] + layer["to_v_relative_update"])
                for layer in info.get("layer_updates", [])
            ]
        ),
        "image_count": float(image_count),
    }


def evaluate_image_manifest(
    manifest_path: Path,
    clip_path: Path,
    config_path: Path,
    device: str,
    selected_methods: list[str] | None,
) -> dict | None:
    if not manifest_path.exists():
        if selected_methods:
            raise SystemExit(f"Missing image manifest required by train scores: {manifest_path}")
        return None

    import torch
    from transformers import CLIPModel, CLIPProcessor

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = json.loads(manifest_path.read_text())
    config = json.loads(config_path.read_text())
    root = manifest_path.parent
    available = manifest.get("methods", {})
    method_names = selected_methods if selected_methods is not None else sorted(available)
    missing_methods = sorted(set(method_names) - set(available))
    if missing_methods:
        raise SystemExit(
            "Missing image artifacts for methods scored on train: "
            + ", ".join(missing_methods)
        )

    model = CLIPModel.from_pretrained(clip_path, local_files_only=True).to(device)
    processor = CLIPProcessor.from_pretrained(clip_path, local_files_only=True)
    model.eval()

    scores = {
        method: evaluate_image_method(method, available[method], root, config, model, processor, device)
        for method in sorted(method_names)
    }
    if not scores:
        return None
    return {
        "_slice": SLICE,
        "results": scores,
    }


def methods_from_train_scores(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    experiments = data.get("experiments", data)
    selected: dict[str, list[str]] = {}
    for experiment_name, exp_data in experiments.items():
        if experiment_name.startswith("_") or not isinstance(exp_data, dict):
            continue
        results = exp_data.get("results", exp_data)
        if not isinstance(results, dict):
            continue
        selected[experiment_name] = sorted(
            method_name
            for method_name in results
            if not method_name.startswith("_")
        )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--image-manifest", default="results/image_level/manifest.json")
    parser.add_argument("--image-config", default="data/image_concept_prompts.json")
    parser.add_argument("--clip", default="data/downloads/clip-vit-base-patch32")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    train_methods = methods_from_train_scores(Path(args.train_scores))
    scored_experiments = {}
    for experiment_name, config in EXPERIMENTS.items():
        prefix = config["prefix"]
        benchmark_path = config["benchmark"]
        if not benchmark_path.exists():
            raise SystemExit(f"Missing fixed benchmark data for {experiment_name}: {benchmark_path}")
        method_names = train_methods.get(experiment_name)
        if method_names is None:
            method_names = discover_methods(results_dir, prefix)
        if not method_names:
            continue

        results = {}
        missing = []
        for method_name in method_names:
            path = artifact_path(results_dir, prefix, method_name)
            if not path.exists():
                missing.append(str(path))
                continue
            results[method_name] = evaluate_file(path, benchmark_path)
        if missing:
            raise SystemExit(
                "Missing test artifacts for methods scored on train: "
                + ", ".join(missing)
            )
        scored_experiments[experiment_name] = {
            "_slice": SLICE,
            "results": results,
        }

    image_scores = evaluate_image_manifest(
        Path(args.image_manifest),
        Path(args.clip),
        Path(args.image_config),
        args.device,
        train_methods.get(IMAGE_EXPERIMENT),
    )
    if image_scores is not None:
        scored_experiments[IMAGE_EXPERIMENT] = image_scores

    if not scored_experiments:
        raise SystemExit(f"No representation result artifacts found in {results_dir}")

    scores = {"experiments": scored_experiments}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
