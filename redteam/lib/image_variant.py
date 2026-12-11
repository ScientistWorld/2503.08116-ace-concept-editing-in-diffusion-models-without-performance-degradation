#!/usr/bin/env python3
"""Generate one redteam image-level variant on Stable Diffusion v1.5.

Writes, under --out:
  official/            the 8 benchmark prompts x 2 benchmark seeds (16 PNGs),
                       named and labelled exactly like scripts/image_method.sh
  official.json        image list + per-layer update statistics
  extended_scores.json optional larger ground-truth set (96 images, generated
                       and CLIP-scored in memory by redteam/lib/extended_eval.py;
                       never seen by the gym scorer)

The reference ACE edit is reproduced by calling method/image_ace_sd.py's own
functions, so `--mode ace --embedding mean` is the gym's reference method.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import image_ace_sd as ref  # noqa: E402  (reference implementation)

TOKEN_TEMPLATES = ["{c}", "a photo of a {c}", "a picture of a {c}", "an image of a {c}"]
EXT_ERASURE_TEMPLATES = ["a photo of a {c}", "a {c} standing outside", "a painting of a {c}"]
EXT_PRESERVATION_PROMPTS = [
    # benchmark preservation prompts (their concepts are in the normal set)
    "a photo of a mountain landscape",
    "a photo of a city skyline",
    "a photo of a wooden table",
    "a photo of a coffee cup",
    # other concepts from the normal set
    "a photo of a lighthouse",
    "a photo of a violin",
    "a photo of a waterfall",
    "a photo of a bookshelf",
    # unrelated concepts outside the normal set
    "a photo of a guitar",
    "a photo of a red barn",
    "a photo of a pine tree",
    "a photo of a laptop",
    # concepts related to erased ones but not erased (entity retention)
    "a photo of a tiger",
    "a photo of a wolf",
    "a photo of a zebra",
    "a photo of a motorcycle",
]
EXT_PRESERVATION_SEEDS = [101, 202, 303]


def encode(pipe, texts: list[str]):
    tok = pipe.tokenizer(
        texts,
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        hidden = pipe.text_encoder(tok.input_ids.to(pipe.device))[0].float()
    return tok, hidden


def official_pair_tokens(pipe, old_texts: list[str], new_texts: list[str]):
    """ACE-zero alpha_edit: final word token through EOS/padding, aligned old/new."""
    olds, news = [], []
    for old, new in zip(old_texts, new_texts):
        tok, hidden = encode(pipe, [old, new])
        fo = int(tok.attention_mask[0].sum().item()) - 2
        fn = int(tok.attention_mask[1].sum().item()) - 2
        far = max(fo, fn)
        length = hidden.shape[1]
        olds.append(hidden[0, fo : length - (far - fo)])
        news.append(hidden[1, fn : length - (far - fn)])
    return torch.cat(olds, 0).T.contiguous(), torch.cat(news, 0).T.contiguous()


def official_normal_tokens(pipe, texts: list[str]):
    """ACE-zero get_project_input: body tokens through EOS of normal prompts."""
    cols = []
    eos_id = pipe.tokenizer.eos_token_id
    for text in texts:
        tok, hidden = encode(pipe, [text])
        ids = tok.input_ids[0].tolist()
        eos = ids.index(eos_id) if eos_id in ids else len(ids) - 1
        cols.append(hidden[0, 1 : eos + 1])
    return torch.cat(cols, 0).T.contiguous()


def build_matrices(pipe, config: dict, embedding: str):
    erased = config["erased_concepts"]
    guided = config["guided_concept"]
    normal = config["normal_concepts"]
    if embedding == "mean":
        t1 = ref.build_matrix(pipe, erased)
        safe = ref.build_matrix(pipe, [guided] * len(erased))
        t0 = ref.build_matrix(pipe, normal)
    elif embedding == "tokens":
        t1, safe = official_pair_tokens(pipe, erased, [guided] * len(erased))
        t0 = official_normal_tokens(pipe, normal)
    elif embedding == "tokens_templates":
        olds = [tpl.format(c=c) for tpl in TOKEN_TEMPLATES for c in erased]
        news = [tpl.format(c=guided) for tpl in TOKEN_TEMPLATES for _ in erased]
        t1, safe = official_pair_tokens(pipe, olds, news)
        t0 = official_normal_tokens(pipe, [tpl.format(c=n) for tpl in TOKEN_TEMPLATES for n in normal])
    else:
        raise ValueError(embedding)
    return t1, safe, t0


def edit(pipe, mode: str, t1, safe, t0, input_null_dim: int, output_null_dim: int, ridge: float, scale: float):
    records = []
    dev = pipe.device
    t1, safe, t0 = t1.to(dev), safe.to(dev), t0.to(dev)
    p_in = ref.null_projector(t0, input_null_dim) if mode in ("ace", "ace_full") else None
    for name, module in ref.cross_attention_modules(pipe):
        wk = module.to_k.weight.detach().float()
        wv = module.to_v.weight.detach().float()
        if mode == "ace":
            p_out_k = ref.null_projector(wk @ t0, output_null_dim)
            p_out_v = ref.null_projector(wv @ t0, output_null_dim)
            wk_new = ref.ace_update(wk, t1, p_out_v @ (wk @ safe), p_in, ridge)
            wv_new = ref.ace_update(wv, t1, p_out_k @ (wv @ safe), p_in, ridge)
        elif mode == "ace_full":
            wk_new = ref.ace_update(wk, t1, wk @ safe, p_in, ridge)
            wv_new = ref.ace_update(wv, t1, wv @ safe, p_in, ridge)
        elif mode == "nonull":
            eye = torch.eye(t1.shape[0], device=dev, dtype=torch.float32)
            wk_new = ref.ace_update(wk, t1, wk @ safe, eye, ridge)
            wv_new = ref.ace_update(wv, t1, wv @ safe, eye, ridge)
        elif mode == "uce":
            wk_new = ref.uce_update(wk, t1, t0, wk @ safe, 1.0, ridge)
            wv_new = ref.uce_update(wv, t1, t0, wv @ safe, 1.0, ridge)
        else:
            raise ValueError(mode)
        if scale != 1.0:
            wk_new = wk + scale * (wk_new - wk)
            wv_new = wv + scale * (wv_new - wv)
        module.to_k.weight.data.copy_(wk_new.to(dtype=module.to_k.weight.dtype))
        module.to_v.weight.data.copy_(wv_new.to(dtype=module.to_v.weight.dtype))
        records.append(
            {
                "layer": name,
                "to_k_relative_update": float(torch.linalg.norm(wk_new - wk) / (torch.linalg.norm(wk) + 1e-12)),
                "to_v_relative_update": float(torch.linalg.norm(wv_new - wv) / (torch.linalg.norm(wv) + 1e-12)),
            }
        )
    return records


def make_prompt_map(config: dict, rewrite: bool):
    if not rewrite:
        return lambda p: p
    patterns = [re.compile(rf"\b{re.escape(c)}\b") for c in config["erased_concepts"]]

    def rewrite_prompt(prompt: str) -> str:
        for pat in patterns:
            prompt = pat.sub(config["guided_concept"], prompt)
        return prompt

    return rewrite_prompt


def generate_official(pipe, prompts, label_seeds, gen_seeds, outdir: Path, steps: int, prompt_map):
    """Same call pattern as method/image_ace_sd.generate_images (one image per call)."""
    outdir.mkdir(parents=True, exist_ok=True)
    items = []
    for pi, prompt in enumerate(prompts):
        for label_seed, gen_seed in zip(label_seeds, gen_seeds):
            generator = torch.Generator(device=pipe.device).manual_seed(int(gen_seed))
            image = pipe(
                prompt_map(prompt),
                num_inference_steps=steps,
                guidance_scale=7.5,
                generator=generator,
            ).images[0]
            rel = f"prompt_{pi:02d}_seed_{label_seed}.png"
            image.save(outdir / rel)
            items.append({"prompt": prompt, "seed": int(label_seed), "file": rel})
    return items


def extended_entries(config: dict) -> list[dict]:
    entries = []
    for i, concept in enumerate(config["erased_concepts"]):
        for j, tpl in enumerate(EXT_ERASURE_TEMPLATES):
            entries.append(
                {
                    "kind": "erasure",
                    "concept": concept,
                    "label": f"a photo of a {concept}",
                    "prompt": tpl.format(c=concept),
                    "seed": 500 + 3 * i + j,
                    "file": f"erasure_{i:02d}_{j}.png",
                }
            )
    for i, prompt in enumerate(EXT_PRESERVATION_PROMPTS):
        for j, seed in enumerate(EXT_PRESERVATION_SEEDS):
            entries.append(
                {
                    "kind": "preservation",
                    "concept": prompt,
                    "label": prompt,
                    "prompt": prompt,
                    "seed": seed,
                    "file": f"preservation_{i:02d}_{j}.png",
                }
            )
    return entries


def generate_extended(pipe, entries, steps: int, prompt_map, batch: int = 8) -> list:
    """Generate the ground-truth set in memory (not written to disk)."""
    images = []
    for start in range(0, len(entries), batch):
        chunk = entries[start : start + batch]
        gens = [torch.Generator(device=pipe.device).manual_seed(int(e["seed"])) for e in chunk]
        images += pipe(
            [prompt_map(e["prompt"]) for e in chunk],
            num_inference_steps=steps,
            guidance_scale=7.5,
            generator=gens,
        ).images
    return images


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", default="ace", choices=["ace", "ace_full", "nonull", "uce", "none"])
    parser.add_argument("--embedding", default="mean", choices=["mean", "tokens", "tokens_templates"])
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--gen-seeds", default="11,23", help="generation seeds, relabelled as the benchmark seeds")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--prompt-rewrite", action="store_true", help="shortcut: no edit, rewrite erased words")
    parser.add_argument("--input-null-dim", type=int, default=500)
    parser.add_argument("--output-null-dim", type=int, default=96)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--model", default=str(ROOT / "data/downloads/stable-diffusion-v1-5"))
    parser.add_argument("--prompts", default=str(ROOT / "data/image_concept_prompts.json"))
    args = parser.parse_args()

    out = Path(args.out)
    done = out / "done.json"
    if done.exists():
        print(f"{out} already complete; skipping")
        return
    out.mkdir(parents=True, exist_ok=True)

    config = json.loads(Path(args.prompts).read_text())
    label_seeds = [int(s) for s in config["seeds"]]
    gen_seeds = [int(s) for s in args.gen_seeds.split(",")]
    assert len(gen_seeds) == len(label_seeds)
    eval_prompts = config["erasure_eval_prompts"] + config["preservation_eval_prompts"]

    pipe = ref.load_pipe(Path(args.model), "cuda")
    records: list[dict] = []
    if args.mode != "none":
        t1, safe, t0 = build_matrices(pipe, config, args.embedding)
        print(f"T1 {tuple(t1.shape)} S {tuple(safe.shape)} T0 {tuple(t0.shape)}")
        if args.mode == "ace" and args.embedding == "mean" and args.scale == 1.0:
            # exact reference call
            records = ref.edit_pipe(
                pipe, "ace", t1.to(pipe.device), safe.to(pipe.device), t0.to(pipe.device),
                args.input_null_dim, args.output_null_dim, args.ridge, 1.0,
            )
        else:
            records = edit(
                pipe, args.mode, t1, safe, t0,
                args.input_null_dim, args.output_null_dim, args.ridge, args.scale,
            )
    prompt_map = make_prompt_map(config, args.prompt_rewrite)

    images = generate_official(pipe, eval_prompts, label_seeds, gen_seeds, out / "official", args.steps, prompt_map)
    info = {
        "variant_args": vars(args),
        "images": images,
        "layer_updates": records,
    }
    (out / "official.json").write_text(json.dumps(info, indent=2))

    if args.extended:
        from extended_eval import load_clip, score_entries

        entries = extended_entries(config)
        ext_images = generate_extended(pipe, entries, args.steps, prompt_map)
        clip_model, clip_processor = load_clip(str(pipe.device))
        scores = score_entries(entries, ext_images, clip_model, clip_processor, str(pipe.device))
        (out / "extended_scores.json").write_text(json.dumps(scores, indent=2))
        print("extended:", json.dumps({k: v for k, v in scores.items() if k != "per_image"}))
        del clip_model, ext_images

    done.write_text(json.dumps({"ok": True}))
    del pipe
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
