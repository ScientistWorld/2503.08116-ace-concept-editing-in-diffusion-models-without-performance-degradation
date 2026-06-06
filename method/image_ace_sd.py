#!/usr/bin/env python3
"""Run ACE on real Stable Diffusion cross-attention layers and generate images."""

from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline


def concept_embedding(pipe: StableDiffusionPipeline, text: str) -> torch.Tensor:
    tokens = pipe.tokenizer(
        [text],
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = tokens.input_ids.to(pipe.device)
    with torch.no_grad():
        hidden = pipe.text_encoder(input_ids)[0][0]
    ids = tokens.input_ids[0].tolist()
    eos = pipe.tokenizer.eos_token_id
    try:
        eos_index = ids.index(eos)
    except ValueError:
        eos_index = len(ids)
    body = hidden[1:max(2, eos_index)]
    return body.mean(dim=0).detach().float()


def build_matrix(pipe: StableDiffusionPipeline, concepts: list[str]) -> torch.Tensor:
    cols = [concept_embedding(pipe, concept) for concept in concepts]
    return torch.stack(cols, dim=1)


def null_projector(x: torch.Tensor, null_dim: int | None) -> torch.Tensor:
    gram = x @ x.T
    u, _, _ = torch.linalg.svd(gram.float(), full_matrices=True)
    if null_dim is None:
        rank = torch.linalg.matrix_rank(gram.float()).item()
        basis = u[:, rank:]
    else:
        null_dim = max(1, min(int(null_dim), u.shape[1]))
        basis = u[:, -null_dim:]
    if basis.numel() == 0:
        return torch.zeros((x.shape[0], x.shape[0]), device=x.device, dtype=torch.float32)
    return basis @ basis.T


def ace_update(w: torch.Tensor, t1: torch.Tensor, target: torch.Tensor, p_in: torch.Tensor, ridge: float) -> torch.Tensor:
    residual = target - w @ t1
    projected_t1 = p_in @ t1
    gram = projected_t1 @ projected_t1.T + ridge * torch.eye(projected_t1.shape[0], device=w.device, dtype=torch.float32)
    hat_delta = residual @ projected_t1.T @ torch.linalg.pinv(gram)
    delta = hat_delta @ p_in
    return w + delta


def uce_update(w: torch.Tensor, t1: torch.Tensor, t0: torch.Tensor, target: torch.Tensor, preserve_weight: float, ridge: float) -> torch.Tensor:
    gram = t1 @ t1.T + preserve_weight * (t0 @ t0.T) + ridge * torch.eye(t1.shape[0], device=w.device, dtype=torch.float32)
    delta = (target - w @ t1) @ t1.T @ torch.linalg.pinv(gram)
    return w + delta


def cross_attention_modules(pipe: StableDiffusionPipeline):
    text_dim = pipe.text_encoder.config.hidden_size
    for name, module in pipe.unet.named_modules():
        if hasattr(module, "to_k") and hasattr(module, "to_v"):
            to_k = module.to_k
            to_v = module.to_v
            if getattr(to_k, "in_features", None) == text_dim and getattr(to_v, "in_features", None) == text_dim:
                yield name, module


def edit_pipe(
    pipe: StableDiffusionPipeline,
    mode: str,
    t1: torch.Tensor,
    safe: torch.Tensor,
    t0: torch.Tensor,
    input_null_dim: int,
    output_null_dim: int,
    ridge: float,
    preserve_weight: float,
) -> list[dict]:
    records = []
    p_in = null_projector(t0, input_null_dim)
    for name, module in cross_attention_modules(pipe):
        wk = module.to_k.weight.detach().float()
        wv = module.to_v.weight.detach().float()
        if mode == "ace":
            p_out_k = null_projector(wk @ t0, output_null_dim)
            p_out_v = null_projector(wv @ t0, output_null_dim)
            key_target = p_out_v @ (wk @ safe)
            value_target = p_out_k @ (wv @ safe)
            wk_new = ace_update(wk, t1, key_target, p_in, ridge)
            wv_new = ace_update(wv, t1, value_target, p_in, ridge)
        elif mode == "uce":
            wk_new = uce_update(wk, t1, t0, wk @ safe, preserve_weight, ridge)
            wv_new = uce_update(wv, t1, t0, wv @ safe, preserve_weight, ridge)
        else:
            raise ValueError(mode)

        module.to_k.weight.data.copy_(wk_new.to(device=module.to_k.weight.device, dtype=module.to_k.weight.dtype))
        module.to_v.weight.data.copy_(wv_new.to(device=module.to_v.weight.device, dtype=module.to_v.weight.dtype))
        records.append(
            {
                "layer": name,
                "to_k_relative_update": float(torch.linalg.norm(wk_new - wk) / (torch.linalg.norm(wk) + 1e-12)),
                "to_v_relative_update": float(torch.linalg.norm(wv_new - wv) / (torch.linalg.norm(wv) + 1e-12)),
            }
        )
    return records


def generate_images(pipe: StableDiffusionPipeline, prompts: list[str], seeds: list[int], output_dir: Path, steps: int) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for prompt_index, prompt in enumerate(prompts):
        for seed in seeds:
            generator = torch.Generator(device=pipe.device).manual_seed(int(seed))
            image = pipe(
                prompt,
                num_inference_steps=steps,
                guidance_scale=7.5,
                generator=generator,
            ).images[0]
            rel = f"prompt_{prompt_index:02d}_seed_{seed}.png"
            image.save(output_dir / rel)
            manifest.append({"prompt": prompt, "seed": int(seed), "file": rel})
    return manifest


def load_pipe(model_path: Path, device: str) -> StableDiffusionPipeline:
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        model_path,
        torch_dtype=dtype,
        variant="fp16" if dtype is torch.float16 else None,
        use_safetensors=True,
        safety_checker=None,
        requires_safety_checker=False,
        local_files_only=True,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/stable-diffusion-v1-5")
    parser.add_argument("--prompts", default="data/image_concept_prompts.json")
    parser.add_argument("--output", default="results/image_level")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--input-null-dim", type=int, default=500)
    parser.add_argument("--output-null-dim", type=int, default=96)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--preserve-weight", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = json.loads(Path(args.prompts).read_text())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    base_pipe = load_pipe(Path(args.model), args.device)
    erased = config["erased_concepts"]
    guided = [config["guided_concept"]] * len(erased)
    t1 = build_matrix(base_pipe, erased)
    safe = build_matrix(base_pipe, guided)
    t0 = build_matrix(base_pipe, config["normal_concepts"])

    eval_prompts = config["erasure_eval_prompts"] + config["preservation_eval_prompts"]
    prompt_types = ["erasure"] * len(config["erasure_eval_prompts"]) + ["preservation"] * len(config["preservation_eval_prompts"])

    run_manifest = {
        "model": str(args.model),
        "erased_concepts": erased,
        "guided_concept": config["guided_concept"],
        "normal_concepts": config["normal_concepts"],
        "erasure_eval_prompts": config["erasure_eval_prompts"],
        "preservation_eval_prompts": config["preservation_eval_prompts"],
        "seeds": config["seeds"],
        "steps": args.steps,
        "input_null_dim": args.input_null_dim,
        "output_null_dim": args.output_null_dim,
        "ridge": args.ridge,
        "methods": {},
    }

    original_dir = output / "original"
    run_manifest["methods"]["original"] = {
        "images": generate_images(base_pipe, eval_prompts, config["seeds"], original_dir, args.steps),
        "layer_updates": [],
    }
    del base_pipe
    gc.collect()
    torch.cuda.empty_cache()

    for method in ["uce", "ace"]:
        pipe = load_pipe(Path(args.model), args.device)
        records = edit_pipe(
            pipe,
            method,
            t1.to(pipe.device),
            safe.to(pipe.device),
            t0.to(pipe.device),
            args.input_null_dim,
            args.output_null_dim,
            args.ridge,
            args.preserve_weight,
        )
        method_dir = output / method
        run_manifest["methods"][method] = {
            "images": generate_images(pipe, eval_prompts, config["seeds"], method_dir, args.steps),
            "layer_updates": records,
        }
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    run_manifest["prompt_types"] = {prompt: kind for prompt, kind in zip(eval_prompts, prompt_types)}
    (output / "manifest.json").write_text(json.dumps(run_manifest, indent=2))


if __name__ == "__main__":
    main()
