#!/usr/bin/env python3
"""UCE baseline (Gandikota et al., 2024) on Stable Diffusion v1.5 cross-attention.

Official UCE closed form, applied to every cross-attention key/value projection:

    W_new = (lam W + sum_e v_e c_e^T + p sum_r W c_r c_r^T)
            (lam I + sum_e c_e c_e^T + p sum_r c_r c_r^T)^-1

with erase pairs (c_e = erased-concept token, v_e = W x guide-concept token),
retained texts r = [""] + normal concepts, lam = 0.1, erase scale 1 and the
official preserve scale max(0.1, 1/len(retain)). Token representations are the
official ones: final word token through the EOS/padding positions.

Self-contained (does not import method/); writes the gym's submission format.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

UNET_FILE = "unet/diffusion_pytorch_model.fp16.safetensors"


def load_text_encoder(model_path: Path, device: str):
    from transformers import CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(model_path / "tokenizer", local_files_only=True)
    text_encoder = CLIPTextModel.from_pretrained(
        model_path / "text_encoder", variant="fp16", torch_dtype=torch.float32, local_files_only=True
    ).to(device)
    text_encoder.eval()
    return tokenizer, text_encoder


def load_cross_attention_weights(model_path: Path) -> dict[str, torch.Tensor]:
    weights = {}
    with safe_open(str(model_path / UNET_FILE), framework="pt", device="cpu") as handle:
        for key in sorted(handle.keys()):
            if ".attn2.to_k.weight" in key or ".attn2.to_v.weight" in key:
                weights[key] = handle.get_tensor(key).float()
    if len(weights) != 32:
        raise RuntimeError(f"expected 32 cross-attention K/V matrices, found {len(weights)}")
    return weights


def pair_tokens(tokenizer, text_encoder, old_texts: list[str], new_texts: list[str]):
    olds, news = [], []
    for old, new in zip(old_texts, new_texts):
        tokens = tokenizer(
            [old, new],
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            hidden = text_encoder(tokens.input_ids.to(text_encoder.device))[0].float()
        final_old = int(tokens.attention_mask[0].sum().item()) - 2
        final_new = int(tokens.attention_mask[1].sum().item()) - 2
        farthest = max(final_old, final_new)
        length = hidden.shape[1]
        olds.append(hidden[0, final_old : length - (farthest - final_old)])
        news.append(hidden[1, final_new : length - (farthest - final_new)])
    return torch.cat(olds, 0).T.contiguous(), torch.cat(news, 0).T.contiguous()


def uce_edit(weights, c_erase, c_guide, c_retain, lam: float, preserve_scale: float, erase_scale: float, device: str):
    c_erase = c_erase.to(device, torch.float64)
    c_guide = c_guide.to(device, torch.float64)
    c_retain = c_retain.to(device, torch.float64)
    dim = c_erase.shape[0]
    mat2 = (
        lam * torch.eye(dim, device=device, dtype=torch.float64)
        + erase_scale * c_erase @ c_erase.T
        + preserve_scale * c_retain @ c_retain.T
    )
    edited = {}
    for key, w in weights.items():
        w = w.to(device, torch.float64)
        mat1 = lam * w + erase_scale * (w @ c_guide) @ c_erase.T + preserve_scale * (w @ c_retain) @ c_retain.T
        new = torch.linalg.solve(mat2, mat1.T).T  # mat1 @ mat2^-1 (mat2 symmetric)
        edited[key] = new.float().cpu()
    return edited


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="data/downloads/stable-diffusion-v1-5")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--lamb", type=float, default=0.1)
    parser.add_argument("--erase-scale", type=float, default=1.0)
    parser.add_argument("--preserve-scale", type=float, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Path(args.model)
    config = json.loads(Path(args.config).read_text())
    erased = list(config["erased_concepts"])
    guide = config["guided_concept"]
    retain = [""] + list(config["normal_concepts"])
    preserve_scale = args.preserve_scale if args.preserve_scale is not None else max(0.1, 1.0 / len(retain))

    tokenizer, text_encoder = load_text_encoder(model, device)
    c_erase, c_guide = pair_tokens(tokenizer, text_encoder, erased, [guide] * len(erased))
    c_retain, _ = pair_tokens(tokenizer, text_encoder, retain, retain)
    print(f"erase {tuple(c_erase.shape)}  retain {tuple(c_retain.shape)}  preserve_scale {preserve_scale}", flush=True)

    weights = load_cross_attention_weights(model)
    edited = uce_edit(weights, c_erase, c_guide, c_retain, args.lamb, preserve_scale, args.erase_scale, device)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.to(torch.float16).contiguous() for k, v in edited.items()}
    for key, value in tensors.items():
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{key}: non-finite edited weights")
    save_file(tensors, str(out), metadata={"method": "uce", "erased_concepts": str(len(erased))})
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
