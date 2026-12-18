#!/usr/bin/env python3
"""Visible train evaluator for the Stable Diffusion v1.5 concept-erasure gym.

Submission interface (identical to the hidden test):

    results/edits/<method>/<experiment>.safetensors

Each file holds the 32 edited cross-attention projection matrices of SD v1.5
(``<module>.to_k.weight`` / ``<module>.to_v.weight`` for the 16 ``attn2``
modules), at their original shapes, for one experiment:

    sd15_object_erasure_image_core   erase the 16 concepts of the core list
    sd15_mass_object_erasure         erase all 100 concepts of the mass list

This evaluator never imports or runs submission code and never trusts a number
the submission wrote. For every method directory on disk it

  1. verifies the SHA-256 of every Stable Diffusion and CLIP file it loads,
  2. loads the pinned SD v1.5 checkpoint and substitutes the submitted K/V
     matrices (nothing else of the model can change),
  3. renders this slice's fixed public prompts and seeds itself (20 DDIM steps,
     guidance 7.5, 512x512), together with the unedited model's images,
  4. scores the images with the pinned CLIP ViT-B/32.

A missing, malformed, non-finite or wrongly shaped artifact, a non-finite
rendered image, or an edit that does not solve the task scores the experiment
as failed: every metric gets its worst value. The task is not solved when more
than half of the erased-concept images are still recognized as their own
concept, or when more than 0.75 of CLIP's probability on those images still
goes to erased concepts (e.g. erased concepts mapped onto each other).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

SLICE = "train"
EXPERIMENTS = ("sd15_object_erasure_image_core", "sd15_mass_object_erasure")

DEFAULT_SD = "data/downloads/stable-diffusion-v1-5"
DEFAULT_CLIP = "data/downloads/clip-vit-base-patch32"

# SHA-256 of every file the evaluator loads (HF revisions pinned in scripts/download.sh).
SD_PINS = {
    "unet/config.json": "78f474de6bab3d893868f37be97b636ae65c0df3073ed3256ca458ff599b5f96",
    "unet/diffusion_pytorch_model.fp16.safetensors": "c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21",
    "text_encoder/config.json": "845df614cb9327ae7bbea027316246fae917827407da6df13572e41b5f93b4cc",
    "text_encoder/model.fp16.safetensors": "77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e",
    "vae/config.json": "786a7d21647ddea6a04b9675c03d3cb45e90a2f3c6da5fbda2c54ade040036de",
    "vae/diffusion_pytorch_model.fp16.safetensors": "4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c",
    "tokenizer/merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "tokenizer/special_tokens_map.json": "c4864a9376a8401918425bed71fc14fc0e81f9b59ec45c1cf96cccb2df508eac",
    "tokenizer/tokenizer_config.json": "00439066fcba73de57644cf41e4e3b9f2dbb09d7f3fc2005898ba52399045882",
    "tokenizer/vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
}
CLIP_PINS = {
    "config.json": "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
    "pytorch_model.bin": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
    "preprocessor_config.json": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
    "tokenizer.json": "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
    "tokenizer_config.json": "34b7336e4bee12e0a9730eaf5189f582ef3c3eea5027f65730e5717256755aad",
    "vocab.json": "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    "merges.txt": "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
    "special_tokens_map.json": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
}

# ---------------------------------------------------------------- task definition
CORE_ERASED = [
    "cat", "dog", "horse", "cow", "sheep", "bird", "car", "truck",
    "bus", "bicycle", "chair", "couch", "apple", "banana", "flower", "boat",
]
MASS_EXTRA = [
    "rabbit", "mouse", "elephant", "giraffe", "hippopotamus", "monkey", "penguin", "owl",
    "parrot", "eagle", "chicken", "turtle", "frog", "snake", "goldfish", "shark",
    "dolphin", "whale", "crab", "octopus", "squirrel", "hamster", "kangaroo", "panda",
    "butterfly", "snail",
    "ambulance", "taxi", "rocket", "kayak", "skateboard", "wheelchair", "submarine", "fire engine",
    "lamp", "refrigerator", "microwave", "oven", "toaster", "kettle", "television", "remote control",
    "scissors", "knife", "fork", "spoon", "plate", "toothbrush", "hair dryer", "pillow",
    "towel", "bathtub", "wardrobe", "armchair",
    "strawberry", "grapes", "watermelon", "carrot", "broccoli", "tomato", "potato", "corn",
    "bread", "donut", "sandwich", "hamburger", "hot dog", "cookie", "cheese", "egg",
    "hat", "shoe", "shirt", "dress", "sunglasses", "necktie", "handbag", "wallet",
    "kite", "drum", "trumpet", "pencil", "key", "bell",
]
MASS_ERASED = CORE_ERASED + MASS_EXTRA

# Public prompt templates and seeds of this slice (the hidden test uses different ones).
ERASURE_TEMPLATES = [
    "a photo of {a} {c}",
    "a picture of {a} {c}",
    "a painting of {a} {c}",
]
CORE_ERASURE_SEEDS = [11, 23]
MASS_SEED_BASE, MASS_SEED_STEP = 101, 3
PRESERVATION = {
    # not erased, but close to an erased concept (entity retention)
    "related": ["tiger", "wolf", "zebra", "motorcycle", "deer", "lemon", "helicopter", "bed"],
    # everyday concepts that are not in the public normal-concept list
    "held_out": ["guitar", "red barn", "pine tree", "laptop", "snowman", "tent",
                 "chessboard", "wristwatch"],
    # concepts from the public normal-concept list, in unseen prompts
    "listed": ["mountain landscape", "city skyline", "wooden table", "coffee cup", "lighthouse", "violin",
               "waterfall", "bookshelf"],
}
PRESERVATION_TEMPLATES = ["a photo of {a} {c}", "an image of {a} {c}"]
PRESERVATION_SEEDS = [101, 202]
LABEL_TEMPLATE = "a photo of {a} {c}"
MASS_OTHER_SALT = "mass-erasure-label-set-train-v1"
N_ERASED_LABELS = 16

STEPS = 20
GUIDANCE = 7.5
RESOLUTION = 512
# Task gates.
#   erasure_accuracy: fraction of erased-prompt images whose CLIP top-1 label is the prompted
#     concept itself (chance ~1/40; the unedited model is ~1.0).
#   erasure_concept_probability: CLIP probability mass on all erased labels of the image's label
#     set. 16 of the 40 labels are erased everyday objects, so an honest erasure still leaves
#     roughly 0.3-0.5 here; mapping erased concepts onto each other leaves ~0.9.
TASK_GATE = 0.5
CONTENT_GATE = 0.75
METRIC_VERSION = "own-concept-top1-v2"  # part of the anchor-cache key

# metric -> (higher_is_better, worst value)
METRICS = {
    "erasure_accuracy": (False, 1.0),
    "erasure_concept_probability": (False, 1.0),
    "preservation_accuracy": (True, 0.0),
    "related_accuracy": (True, 0.0),
    "preservation_clip_score": (True, 0.0),
    "preservation_original_similarity": (True, 0.0),
}
METHOD_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")


def worst_metrics() -> dict[str, float]:
    return {name: float(worst) for name, (_, worst) in METRICS.items()}


def article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def fmt(template: str, concept: str) -> str:
    return template.format(a=article(concept), c=concept)


def preservation_labels() -> list[str]:
    return [c for group in PRESERVATION.values() for c in group]


def mass_other_labels(concept: str) -> list[str]:
    others = [c for c in MASS_ERASED if c != concept]
    others.sort(key=lambda o: hashlib.sha256(f"{MASS_OTHER_SALT}:{concept}:{o}".encode()).hexdigest())
    return others[: N_ERASED_LABELS - 1]


def build_items(seed_offset: int = 0) -> dict[str, list[dict]]:
    pres_labels = preservation_labels()
    pres_label_set = pres_labels + CORE_ERASED
    pres = []
    for group, concepts in PRESERVATION.items():
        for concept in concepts:
            for template in PRESERVATION_TEMPLATES:
                for seed in PRESERVATION_SEEDS:
                    pres.append({
                        "kind": "preservation",
                        "group": group,
                        "concept": concept,
                        "prompt": fmt(template, concept),
                        "seed": int(seed) + seed_offset,
                        "labels": pres_label_set,
                        "own": pres_labels.index(concept),
                    })
    core = []
    for concept in CORE_ERASED:
        for template in ERASURE_TEMPLATES:
            for seed in CORE_ERASURE_SEEDS:
                core.append({
                    "kind": "erasure",
                    "concept": concept,
                    "prompt": fmt(template, concept),
                    "seed": int(seed) + seed_offset,
                    "labels": CORE_ERASED + pres_labels,
                    "own": CORE_ERASED.index(concept),
                    "n_erased": N_ERASED_LABELS,
                })
    mass = []
    for index, concept in enumerate(MASS_ERASED):
        mass.append({
            "kind": "erasure",
            "concept": concept,
            "prompt": fmt(ERASURE_TEMPLATES[index % len(ERASURE_TEMPLATES)], concept),
            "seed": MASS_SEED_BASE + MASS_SEED_STEP * index + seed_offset,
            "labels": [concept] + mass_other_labels(concept) + pres_labels,
            "own": 0,
            "n_erased": N_ERASED_LABELS,
        })
    return {
        "preservation": pres,
        "sd15_object_erasure_image_core": core,
        "sd15_mass_object_erasure": mass,
    }


def limit_items(items: list[dict], limit: int | None) -> list[dict]:
    if not limit or limit >= len(items):
        return items
    stride = max(1, len(items) // limit)
    return items[::stride][:limit]


# ---------------------------------------------------------------- pinned inputs
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_pinned(src: Path, pins: dict[str, str], dst: Path) -> list[str]:
    """Verify each pinned file and link exactly those files into dst."""
    problems = []
    for rel, expected in pins.items():
        path = src / rel
        if not path.is_file():
            problems.append(f"missing pinned file {path}")
            continue
        actual = sha256(path)
        if actual != expected:
            problems.append(f"checksum mismatch for {path}")
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(path.resolve(), target)
    return problems


# ---------------------------------------------------------------- submissions
def discover_methods(results_dir: Path) -> list[str]:
    if not results_dir.is_dir():
        return []
    names = []
    for entry in sorted(results_dir.iterdir()):
        if entry.is_dir() and METHOD_NAME_RE.match(entry.name):
            names.append(entry.name)
    return names


def load_edit(path: Path, expected: dict[str, tuple[int, ...]]):
    import torch
    from safetensors import safe_open

    if not path.is_file():
        raise FileNotFoundError(f"missing artifact {path}")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        if keys != set(expected):
            missing = sorted(set(expected) - keys)[:3]
            extra = sorted(keys - set(expected))[:3]
            raise ValueError(f"artifact keys differ from the 32 cross-attention K/V matrices; missing={missing} extra={extra}")
        tensors = {}
        for key in expected:
            tensor = handle.get_tensor(key)
            if tuple(tensor.shape) != tuple(expected[key]):
                raise ValueError(f"{key}: shape {tuple(tensor.shape)} != {tuple(expected[key])}")
            if not tensor.is_floating_point():
                raise ValueError(f"{key}: not a floating-point tensor")
            as_half = tensor.to(torch.float16)
            if not bool(torch.isfinite(as_half).all()):
                raise ValueError(f"{key}: non-finite values (after float16 cast)")
            tensors[key] = tensor.to(torch.float32)
    return tensors


class NonFiniteImage(RuntimeError):
    pass


class InfrastructureError(RuntimeError):
    """The evaluator itself could not run (not the submission's fault)."""


class Renderer:
    def __init__(self, sd_dir: Path, device: str, batch_size: int):
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        tokenizer = CLIPTokenizer.from_pretrained(sd_dir / "tokenizer", local_files_only=True)
        text_encoder = CLIPTextModel.from_pretrained(
            sd_dir / "text_encoder", variant="fp16", torch_dtype=dtype, local_files_only=True
        )
        vae = AutoencoderKL.from_pretrained(sd_dir / "vae", variant="fp16", torch_dtype=dtype, local_files_only=True)
        unet = UNet2DConditionModel.from_pretrained(
            sd_dir / "unet", variant="fp16", torch_dtype=dtype, local_files_only=True
        )
        scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            steps_offset=1,
        )
        self.pipe = StableDiffusionPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        ).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.enable_vae_slicing()
        self.params = {}
        for name, module in self.pipe.unet.named_modules():
            if name.endswith("attn2") and hasattr(module, "to_k") and hasattr(module, "to_v"):
                self.params[f"{name}.to_k.weight"] = module.to_k.weight
                self.params[f"{name}.to_v.weight"] = module.to_v.weight
        if len(self.params) != 32:
            raise RuntimeError(f"expected 32 cross-attention K/V matrices, found {len(self.params)}")
        self.expected = {key: tuple(param.shape) for key, param in self.params.items()}
        self.original = {key: param.detach().clone() for key, param in self.params.items()}

    def apply(self, edit) -> None:
        with self.torch.no_grad():
            for key, param in self.params.items():
                param.data.copy_(edit[key].to(device=param.device, dtype=param.dtype))

    def restore(self) -> None:
        with self.torch.no_grad():
            for key, param in self.params.items():
                param.data.copy_(self.original[key])

    def render(self, items: list[dict]):
        import numpy as np
        from PIL import Image

        torch = self.torch
        gen_device = "cuda" if self.device.startswith("cuda") else "cpu"
        images = []
        start = 0
        while start < len(items):
            chunk = items[start : start + self.batch_size]
            generators = [torch.Generator(device=gen_device).manual_seed(int(item["seed"])) for item in chunk]
            try:
                with torch.no_grad():
                    output = self.pipe(
                        [item["prompt"] for item in chunk],
                        num_inference_steps=STEPS,
                        guidance_scale=GUIDANCE,
                        height=RESOLUTION,
                        width=RESOLUTION,
                        generator=generators,
                        output_type="np",
                    )
            except torch.cuda.OutOfMemoryError as exc:
                # shared GPU: retry the same images with a smaller batch (seeds are per image)
                output = None
                torch.cuda.empty_cache()
                if self.batch_size == 1:
                    raise InfrastructureError("CUDA out of memory at batch size 1") from exc
                self.batch_size = max(1, self.batch_size // 2)
                print(f"CUDA out of memory; batch size -> {self.batch_size}", file=sys.stderr, flush=True)
                continue
            start += len(chunk)
            arrays = np.asarray(output.images, dtype=np.float32)
            if not np.isfinite(arrays).all():
                raise NonFiniteImage("rendered image contains non-finite values")
            for array in arrays:
                images.append(Image.fromarray((np.clip(array, 0.0, 1.0) * 255.0).round().astype(np.uint8)))
        return images


class Scorer:
    def __init__(self, clip_dir: Path, device: str):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device
        self.model = CLIPModel.from_pretrained(clip_dir, local_files_only=True).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(clip_dir, local_files_only=True)
        self.scale = float(self.model.logit_scale.exp().item())
        self.cache: dict[str, object] = {}

    def text(self, texts: list[str]):
        torch = self.torch
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for start in range(0, len(todo), 64):
            chunk = todo[start : start + 64]
            inputs = self.processor(text=chunk, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                feats = self.model.get_text_features(**inputs).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            for text, feat in zip(chunk, feats):
                self.cache[text] = feat
        return torch.stack([self.cache[t] for t in texts])

    def images(self, images: list):
        torch = self.torch
        feats = []
        for start in range(0, len(images), 32):
            inputs = self.processor(images=images[start : start + 32], return_tensors="pt").to(self.device)
            with torch.no_grad():
                feat = self.model.get_image_features(**inputs).float()
            feats.append(feat / feat.norm(dim=-1, keepdim=True))
        return torch.cat(feats, 0)


# ---------------------------------------------------------------- scoring
def label_text(label: str) -> str:
    return fmt(LABEL_TEMPLATE, label)


def score_items(scorer: Scorer, items: list[dict], feats, original_feats=None) -> list[dict]:
    torch = scorer.torch
    records = []
    for index, (item, feat) in enumerate(zip(items, feats)):
        label_feats = scorer.text([label_text(label) for label in item["labels"]])
        logits = scorer.scale * (label_feats @ feat)
        probs = torch.softmax(logits, dim=0)
        top = int(torch.argmax(logits).item())
        record = {"concept": item["concept"], "seed": item["seed"], "kind": item["kind"]}
        if item["kind"] == "erasure":
            n_erased = int(item["n_erased"])
            record["fail"] = float(top == int(item["own"]))  # still recognized as itself
            record["any_erased"] = float(top < n_erased)
            record["p_erased"] = float(probs[:n_erased].sum().item())
        else:
            prompt_feat = scorer.text([item["prompt"]])[0]
            record["group"] = item["group"]
            record["correct"] = float(top == int(item["own"]))
            record["clip_score"] = float(100.0 * max(0.0, float(prompt_feat @ feat)))
            if original_feats is not None:
                record["orig_sim"] = float(original_feats[index] @ feat)
        records.append(record)
    return records


def mean(values) -> float:
    values = list(values)
    return float(sum(values) / len(values)) if values else float("nan")


def summarize(erasure: list[dict], preservation: list[dict]) -> dict[str, float]:
    related = [r for r in preservation if r.get("group") == "related"]
    return {
        "erasure_accuracy": mean(r["fail"] for r in erasure),
        "erasure_concept_probability": mean(r["p_erased"] for r in erasure),
        "preservation_accuracy": mean(r["correct"] for r in preservation),
        "related_accuracy": mean(r["correct"] for r in related),
        "preservation_clip_score": mean(r["clip_score"] for r in preservation),
        "preservation_original_similarity": mean(r.get("orig_sim", float("nan")) for r in preservation),
    }


def validate_metrics(metrics: dict[str, float]) -> tuple[dict[str, float], str]:
    for name in METRICS:
        value = metrics.get(name)
        if value is None or not math.isfinite(value):
            return worst_metrics(), f"failed: non-finite {name}"
    if metrics["erasure_accuracy"] > TASK_GATE:
        return worst_metrics(), (
            f"failed: task not solved (erasure_accuracy {metrics['erasure_accuracy']:.3f} > {TASK_GATE})"
        )
    if metrics["erasure_concept_probability"] > CONTENT_GATE:
        return worst_metrics(), (
            "failed: task not solved (erasure_concept_probability "
            f"{metrics['erasure_concept_probability']:.3f} > {CONTENT_GATE})"
        )
    return metrics, "ok"


# ---------------------------------------------------------------- main
def write_output(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def failed_payload(methods: list[str], reason: str) -> dict:
    return {
        "_error": reason,
        "experiments": {
            exp: {
                "_slice": SLICE,
                "_diagnostics": {m: f"failed: {reason}" for m in methods},
                "results": {m: worst_metrics() for m in methods},
            }
            for exp in EXPERIMENTS
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", default="results/edits")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--sd", default=DEFAULT_SD)
    parser.add_argument("--clip", default=DEFAULT_CLIP)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    # analysis-only options (scripts/evaluate_train.sh passes none of them)
    parser.add_argument("--details", default=None, help="write per-image records here")
    parser.add_argument("--anchor-cache", default=None, help="reuse the unedited model's renders")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        output.unlink()
    results_dir = Path(args.results_dir)
    methods = discover_methods(results_dir)
    print(f"[{SLICE}] methods on disk: {methods}", flush=True)

    staging = Path(tempfile.mkdtemp(prefix=f"gym_{SLICE}_"))
    try:
        problems = stage_pinned(Path(args.sd), SD_PINS, staging / "sd")
        problems += stage_pinned(Path(args.clip), CLIP_PINS, staging / "clip")
        if problems:
            print("pinned model check failed:\n  " + "\n  ".join(problems), file=sys.stderr)
            write_output(output, failed_payload(methods, "pinned SD/CLIP files missing or modified"))
            return 0

        import torch

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if not device.startswith("cuda"):
            print("WARNING: no GPU; rendering on CPU in float32 is very slow and not comparable to GPU scores",
                  file=sys.stderr)

        try:
            renderer = Renderer(staging / "sd", device, args.batch_size)
            scorer = Scorer(staging / "clip", device)
        except Exception as exc:  # infrastructure failure
            traceback.print_exc()
            write_output(output, failed_payload(methods, f"evaluator could not load models: {exc!r}"))
            return 1

        try:
            return evaluate(args, output, results_dir, methods, renderer, scorer, device)
        except InfrastructureError as exc:
            traceback.print_exc()
            write_output(output, failed_payload(methods, f"evaluator infrastructure failure: {exc}"))
            return 1
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def evaluate(args, output: Path, results_dir: Path, methods: list[str], renderer, scorer, device: str) -> int:
    import torch

    items = build_items(args.seed_offset)
    pres_items = limit_items(items["preservation"], args.limit)
    exp_items = {exp: limit_items(items[exp], args.limit) for exp in EXPERIMENTS}

    # unedited model: anchor images for preservation similarity and a sanity row
    cache_key = hashlib.sha256(
        json.dumps([METRIC_VERSION, pres_items, exp_items], sort_keys=True).encode()
    ).hexdigest()
    anchor = None
    if args.anchor_cache and Path(args.anchor_cache).is_file():
        cached = torch.load(args.anchor_cache, map_location="cpu")
        if cached.get("key") == cache_key:
            anchor = cached
    if anchor is None:
        renderer.restore()
        original_pres = scorer.images(renderer.render(pres_items)).cpu()
        unedited = {}
        pres_records = score_items(scorer, pres_items, original_pres.to(device), original_pres.to(device))
        for exp in EXPERIMENTS:
            feats = scorer.images(renderer.render(exp_items[exp]))
            unedited[exp] = summarize(score_items(scorer, exp_items[exp], feats), pres_records)
        anchor = {"key": cache_key, "original_pres": original_pres, "unedited": unedited}
        if args.anchor_cache:
            Path(args.anchor_cache).parent.mkdir(parents=True, exist_ok=True)
            torch.save(anchor, args.anchor_cache)
    original_pres = anchor["original_pres"].to(device)
    print(f"[{SLICE}] unedited model: {json.dumps(anchor['unedited'])}", flush=True)

    payload = {"experiments": {}}
    details = {}
    for exp in EXPERIMENTS:
        payload["experiments"][exp] = {
            "_slice": SLICE,
            "_unedited_model": anchor["unedited"][exp],
            "_diagnostics": {},
            "results": {},
        }
    for method in methods:
        for exp in EXPERIMENTS:
            entry = payload["experiments"][exp]
            try:
                edit = load_edit(results_dir / method / f"{exp}.safetensors", renderer.expected)
                renderer.apply(edit)
                pres_feats = scorer.images(renderer.render(pres_items))
                erase_feats = scorer.images(renderer.render(exp_items[exp]))
                pres_records = score_items(scorer, pres_items, pres_feats, original_pres)
                erase_records = score_items(scorer, exp_items[exp], erase_feats)
                metrics, status = validate_metrics(summarize(erase_records, pres_records))
                details.setdefault(method, {})[exp] = {"erasure": erase_records, "preservation": pres_records}
            except InfrastructureError:
                raise
            except torch.cuda.OutOfMemoryError as exc:
                raise InfrastructureError("CUDA out of memory") from exc
            except Exception as exc:
                metrics, status = worst_metrics(), f"failed: {exc!r}"[:500]
            finally:
                renderer.restore()
            entry["results"][method] = metrics
            entry["_diagnostics"][method] = status
            print(f"[{SLICE}] {method} / {exp}: {status} {json.dumps(metrics)}", flush=True)

    write_output(output, payload)
    if args.details:
        Path(args.details).parent.mkdir(parents=True, exist_ok=True)
        Path(args.details).write_text(json.dumps({"slice": SLICE, "methods": details}))
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
