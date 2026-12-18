#!/usr/bin/env python3
"""ACE (paper 2503.08116) on Stable Diffusion v1.5 cross-attention.

For every cross-attention layer (16 ``attn2`` modules) ACE edits the key and
value projections W_k, W_v with the paper's three steps:

  1. Concept erasing (Eq. 5): fit the erased-concept representations T1 to the
     guide-concept ("safe") representations S.
  2. Null-space projection (Eq. 7-8): the perturbation acts only through
     P = U_hat U_hat^T, the projector onto the smallest-eigenvalue directions
     of T0 T0^T for the normal-concept representations T0 (null dim 500, the
     paper's SD v1.4 setting), so (W + Delta P) T0 ~= W T0.
  3. Cross null-space projection (Eq. 10-11): the key target W_k S is
     projected onto the null space of the normal *value* outputs W_v T0, and
     the value target W_v S onto the null space of the normal *key* outputs.

Closed form (Eq. 12, regularized least-squares form):
    Delta = (target - W T1) (P T1)^T [(P T1)(P T1)^T + ridge I]^-1 P
The official ACE-zero code solves (lamb (K1 K1^T P) + lamda I) with lamda = 1000,
lamb = 0.1 (edit/run.sh) for its 1000-concept edits, i.e. the AlphaEdit-style
update R K1^T P (K1 K1^T P + (lamda/lamb) I)^-1 -- this projected least squares
with ridge lamda/lamb = 1e4. K1 K1^T grows with the number of edited prompts,
so the gym keeps the official regularization *per edited prompt*:
ridge = 10 x (number of erased prompts) (1e4 at 1000 prompts; 160 for the
16-concept list, 1000 for the 100-concept list). The absolute 1e4 barely edits
16 or 100 concepts (erased images stay recognizable), and an unregularized
solve over-edits (preservation collapses).

Token representations follow the official ACE-zero / UCE code: for an erased
concept and its guide prompt, the text-encoder hidden states from the final
word token through the EOS/padding positions (aligned between the two prompts).
For the normal concepts T0, the official get_project_input(_3) feeds all 77
positions of every normal prompt (BOS, words, EOS and padding) into T0 T0^T
(it slices the words but then reshapes the full hidden states), so the null
space also protects the padding/EOS positions that carry most of a prompt's
content in SD's cross-attention. ``--t0-positions words_eos`` keeps only the
word tokens through EOS (the earlier gym version).

Output: one safetensors file with the 32 edited ``<module>.to_k.weight`` /
``<module>.to_v.weight`` matrices, the submission format of the gym.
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
    """Original to_k / to_v matrices of the 16 cross-attention modules (float32, CPU)."""
    weights = {}
    with safe_open(str(model_path / UNET_FILE), framework="pt", device="cpu") as handle:
        for key in sorted(handle.keys()):
            if ".attn2.to_k.weight" in key or ".attn2.to_v.weight" in key:
                weights[key] = handle.get_tensor(key).float()
    if len(weights) != 32:
        raise RuntimeError(f"expected 32 cross-attention K/V matrices, found {len(weights)}")
    return weights


def module_names(weights: dict[str, torch.Tensor]) -> list[str]:
    return sorted({key.rsplit(".to_", 1)[0] for key in weights})


def encode(tokenizer, text_encoder, texts: list[str]):
    tokens = tokenizer(
        texts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        hidden = text_encoder(tokens.input_ids.to(text_encoder.device))[0].float()
    return tokens, hidden


def pair_tokens(tokenizer, text_encoder, old_texts: list[str], new_texts: list[str]):
    """Official ACE-zero / UCE token pairs: final word token through padding, aligned."""
    olds, news = [], []
    for old, new in zip(old_texts, new_texts):
        tokens, hidden = encode(tokenizer, text_encoder, [old, new])
        final_old = int(tokens.attention_mask[0].sum().item()) - 2
        final_new = int(tokens.attention_mask[1].sum().item()) - 2
        farthest = max(final_old, final_new)
        length = hidden.shape[1]
        olds.append(hidden[0, final_old : length - (farthest - final_old)])
        news.append(hidden[1, final_new : length - (farthest - final_new)])
    return torch.cat(olds, 0).T.contiguous(), torch.cat(news, 0).T.contiguous()


T0_POSITIONS = ("all", "words_eos")


def normal_tokens(tokenizer, text_encoder, texts: list[str], positions: str = "all") -> torch.Tensor:
    """Normal-concept representations T0 (768 x columns).

    positions="all": every position of the padded prompt (what the official
    get_project_input_3 effectively uses); "words_eos": word tokens through EOS.
    """
    if positions not in T0_POSITIONS:
        raise ValueError(f"positions must be one of {T0_POSITIONS}")
    cols = []
    eos_id = tokenizer.eos_token_id
    for text in texts:
        tokens, hidden = encode(tokenizer, text_encoder, [text])
        if positions == "all":
            cols.append(hidden[0])
            continue
        ids = tokens.input_ids[0].tolist()
        eos = ids.index(eos_id) if eos_id in ids else len(ids) - 1
        cols.append(hidden[0, 1 : eos + 1])
    return torch.cat(cols, 0).T.contiguous()


def null_projector(x: torch.Tensor, null_dim: int) -> torch.Tensor:
    """P = U_hat U_hat^T over the null_dim smallest-eigenvalue directions of x x^T (Eq. 8, App. B.2)."""
    gram = x @ x.T
    u, _, _ = torch.linalg.svd(gram.float(), full_matrices=True)
    null_dim = max(1, min(int(null_dim), u.shape[1]))
    basis = u[:, -null_dim:]
    return basis @ basis.T


def ace_update(w: torch.Tensor, t1: torch.Tensor, target: torch.Tensor, p_in: torch.Tensor, ridge: float) -> torch.Tensor:
    """argmin_Delta ||(W + Delta P) T1 - target||^2 (Eq. 10/11); returns W + Delta P."""
    residual = target - w @ t1
    projected_t1 = p_in @ t1
    gram = projected_t1 @ projected_t1.T + ridge * torch.eye(projected_t1.shape[0], device=w.device, dtype=torch.float32)
    hat_delta = residual @ projected_t1.T @ torch.linalg.pinv(gram)
    return w + hat_delta @ p_in


def ace_edit(
    weights: dict[str, torch.Tensor],
    t1: torch.Tensor,
    safe: torch.Tensor,
    t0: torch.Tensor,
    input_null_dim: int = 500,
    output_null_dim: int = 96,
    ridge: float = 160.0,
    device: str = "cuda",
    input_projection: bool = True,
    cross_projection: bool = True,
    scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    t1, safe, t0 = t1.to(device), safe.to(device), t0.to(device)
    if input_projection:
        p_in = null_projector(t0, input_null_dim)
    else:
        p_in = torch.eye(t0.shape[0], device=device, dtype=torch.float32)
    edited = {}
    for name in module_names(weights):
        wk = weights[f"{name}.to_k.weight"].to(device)
        wv = weights[f"{name}.to_v.weight"].to(device)
        key_target = wk @ safe
        value_target = wv @ safe
        if cross_projection:
            p_out_k = null_projector(wk @ t0, output_null_dim)
            p_out_v = null_projector(wv @ t0, output_null_dim)
            key_target = p_out_v @ key_target
            value_target = p_out_k @ value_target
        wk_new = ace_update(wk, t1, key_target, p_in, ridge)
        wv_new = ace_update(wv, t1, value_target, p_in, ridge)
        if scale != 1.0:
            wk_new = wk + scale * (wk_new - wk)
            wv_new = wv + scale * (wv_new - wv)
        edited[f"{name}.to_k.weight"] = wk_new.cpu()
        edited[f"{name}.to_v.weight"] = wv_new.cpu()
    return edited


def edit_diagnostics(weights, edited, t1: torch.Tensor, t0: torch.Tensor, input_null_dim: int) -> dict:
    """Scale diagnostics: how much erased-token energy lies in the null space, eigenvalues of the
    projected Gram (to compare with the ridge), and the relative size of the K/V updates."""
    t1, t0 = t1.float(), t0.float()
    p_in = null_projector(t0.to(t1.device), input_null_dim)
    projected = p_in @ t1
    eig = torch.linalg.eigvalsh(projected @ projected.T).flip(0).clamp_min(0)
    rel = [float((edited[k].float() - weights[k].float()).norm() / weights[k].float().norm()) for k in sorted(weights)]
    return {
        "t1_energy_in_null_space": float(projected.square().sum() / t1.square().sum()),
        "projected_gram_eig_top": float(eig[0]),
        "projected_gram_eig_10": float(eig[min(9, len(eig) - 1)]),
        "projected_gram_eig_100": float(eig[min(99, len(eig) - 1)]),
        "projected_gram_trace": float(eig.sum()),
        "t0_leak": float((p_in @ t0).norm() / t0.norm()),
        "relative_update_mean": sum(rel) / len(rel),
        "relative_update_max": max(rel),
    }


def save_edit(path: Path, edited: dict[str, torch.Tensor], metadata: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {key: value.to(torch.float16).contiguous() for key, value in edited.items()}
    for key, value in tensors.items():
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{key}: non-finite edited weights")
    save_file(tensors, str(path), metadata={k: str(v) for k, v in metadata.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="data/downloads/stable-diffusion-v1-5")
    parser.add_argument("--config", required=True, help="JSON with erased_concepts, guided_concept, normal_concepts")
    parser.add_argument("--output", required=True, help="path of the .safetensors edit to write")
    parser.add_argument("--input-null-dim", type=int, default=500)
    parser.add_argument("--output-null-dim", type=int, default=96)
    parser.add_argument("--ridge-per-prompt", type=float, default=10.0,
                        help="ridge = this x number of erased prompts (official lamda/lamb = 1e4 at 1000 prompts)")
    parser.add_argument("--ridge", type=float, default=None, help="absolute ridge (overrides --ridge-per-prompt)")
    parser.add_argument("--t0-positions", choices=T0_POSITIONS, default="all")
    parser.add_argument("--no-cross-projection", action="store_true", help="official code path (P_outs unused)")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Path(args.model)
    config = json.loads(Path(args.config).read_text())
    erased = list(config["erased_concepts"])
    guide = config["guided_concept"]
    normal = list(config["normal_concepts"])

    tokenizer, text_encoder = load_text_encoder(model, device)
    ridge = args.ridge if args.ridge is not None else args.ridge_per_prompt * len(erased)
    t1, safe = pair_tokens(tokenizer, text_encoder, erased, [guide] * len(erased))
    t0 = normal_tokens(tokenizer, text_encoder, normal, args.t0_positions)
    print(f"T1 {tuple(t1.shape)}  S {tuple(safe.shape)}  T0 {tuple(t0.shape)}", flush=True)

    weights = load_cross_attention_weights(model)
    print(f"ridge {ridge:g}", flush=True)
    edited = ace_edit(weights, t1, safe, t0, args.input_null_dim, args.output_null_dim, ridge, device,
                      cross_projection=not args.no_cross_projection)
    print(json.dumps(edit_diagnostics(weights, edited, t1, t0, args.input_null_dim)), flush=True)
    save_edit(
        Path(args.output),
        edited,
        {
            "method": "ace",
            "erased_concepts": len(erased),
            "input_null_dim": args.input_null_dim,
            "output_null_dim": args.output_null_dim,
            "ridge": ridge,
            "t0_positions": args.t0_positions,
            "cross_projection": not args.no_cross_projection,
        },
    )
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
