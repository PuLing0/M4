#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = REPO_ROOT / "model" / "gpt2"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "project" / "step1" / "outputs"


@dataclass
class LayerReconstructionError:
    layer: int
    rank: int
    hidden_size: int
    err_kv: float
    err_k: float
    err_v: float
    cache_ratio: float
    cache_reduction: float


def parse_rank_list(value: str) -> list[int]:
    ranks = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not ranks:
        raise argparse.ArgumentTypeError("At least one rank is required.")
    if any(rank <= 0 for rank in ranks):
        raise argparse.ArgumentTypeError(f"Ranks must be positive integers: {value}")
    return sorted(set(ranks))


def load_gpt2(model_path: Path):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    if model.config.model_type != "gpt2":
        raise ValueError(f"Expected GPT-2 model_type, got {model.config.model_type!r}")
    model.eval()
    return model


def split_gpt2_qkv(block, hidden_size: int) -> tuple[torch.Tensor, ...]:
    W_qkv = block.attn.c_attn.weight.detach().float()
    b_qkv = block.attn.c_attn.bias.detach().float()

    if W_qkv.shape != (hidden_size, 3 * hidden_size):
        raise ValueError(
            f"Unexpected c_attn.weight shape {tuple(W_qkv.shape)}, "
            f"expected {(hidden_size, 3 * hidden_size)}"
        )
    if b_qkv.shape != (3 * hidden_size,):
        raise ValueError(
            f"Unexpected c_attn.bias shape {tuple(b_qkv.shape)}, "
            f"expected {(3 * hidden_size,)}"
        )

    W_q, W_k, W_v = W_qkv.split(hidden_size, dim=1)
    b_q, b_k, b_v = b_qkv.split(hidden_size, dim=0)
    return W_q, W_k, W_v, b_q, b_k, b_v


def factorize_kv_naive_svd(
    W_k: torch.Tensor,
    W_v: torch.Tensor,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, float]:
    hidden_size = W_k.shape[0]
    W_kv = torch.cat([W_k, W_v], dim=1)
    max_rank = min(W_kv.shape)
    if rank > max_rank:
        raise ValueError(f"rank={rank} exceeds maximum possible rank={max_rank}")

    U, S, Vh = torch.linalg.svd(W_kv, full_matrices=False)
    if not torch.all(S[:-1] >= S[1:]):
        raise RuntimeError("torch.linalg.svd returned singular values out of order.")

    U_r = U[:, :rank]
    S_r = S[:rank]
    Vh_r = Vh[:rank, :]

    sqrt_S = torch.sqrt(S_r)
    D_kv = U_r * sqrt_S.unsqueeze(0)
    U_kv = sqrt_S.unsqueeze(1) * Vh_r
    U_k = U_kv[:, :hidden_size]
    U_v = U_kv[:, hidden_size:]

    W_hat = D_kv @ U_kv
    W_k_hat = D_kv @ U_k
    W_v_hat = D_kv @ U_v

    err_kv = relative_fro_error(W_kv, W_hat)
    err_k = relative_fro_error(W_k, W_k_hat)
    err_v = relative_fro_error(W_v, W_v_hat)
    return D_kv, U_k, U_v, err_kv, err_k, err_v


def relative_fro_error(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    denom = torch.norm(original, p="fro")
    if denom.item() == 0:
        return 0.0
    return (torch.norm(original - reconstructed, p="fro") / denom).item()


def save_layer_factorization(
    out_dir: Path,
    layer_idx: int,
    rank: int,
    hidden_size: int,
    D_kv: torch.Tensor,
    U_k: torch.Tensor,
    U_v: torch.Tensor,
    b_k: torch.Tensor,
    b_v: torch.Tensor,
    err_kv: float,
    err_k: float,
    err_v: float,
) -> None:
    payload = {
        "layer": layer_idx,
        "rank": rank,
        "hidden_size": hidden_size,
        "D_kv": D_kv.half().cpu(),
        "U_k": U_k.half().cpu(),
        "U_v": U_v.half().cpu(),
        "b_k": b_k.half().cpu(),
        "b_v": b_v.half().cpu(),
        "err_kv": err_kv,
        "err_k": err_k,
        "err_v": err_v,
    }
    torch.save(payload, out_dir / f"layer_{layer_idx:02d}.pt")


def run_for_rank(model, rank: int, output_root: Path) -> list[LayerReconstructionError]:
    hidden_size = model.config.n_embd
    full_kv_dim = 2 * hidden_size
    out_dir = output_root / f"gpt2_svd_rank{rank}"
    out_dir.mkdir(parents=True, exist_ok=True)

    errors: list[LayerReconstructionError] = []
    for layer_idx, block in enumerate(model.transformer.h):
        _, W_k, W_v, _, b_k, b_v = split_gpt2_qkv(block, hidden_size)
        D_kv, U_k, U_v, err_kv, err_k, err_v = factorize_kv_naive_svd(
            W_k=W_k,
            W_v=W_v,
            rank=rank,
        )

        save_layer_factorization(
            out_dir=out_dir,
            layer_idx=layer_idx,
            rank=rank,
            hidden_size=hidden_size,
            D_kv=D_kv,
            U_k=U_k,
            U_v=U_v,
            b_k=b_k,
            b_v=b_v,
            err_kv=err_kv,
            err_k=err_k,
            err_v=err_v,
        )

        errors.append(
            LayerReconstructionError(
                layer=layer_idx,
                rank=rank,
                hidden_size=hidden_size,
                err_kv=err_kv,
                err_k=err_k,
                err_v=err_v,
                cache_ratio=rank / full_kv_dim,
                cache_reduction=full_kv_dim / rank,
            )
        )

    write_rank_summary(out_dir, errors)
    return errors


def write_rank_summary(out_dir: Path, errors: list[LayerReconstructionError]) -> None:
    payload = [asdict(item) for item in errors]
    (out_dir / "reconstruction_errors.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    avg = {
        "rank": errors[0].rank,
        "layers": len(errors),
        "avg_err_kv": sum(item.err_kv for item in errors) / len(errors),
        "avg_err_k": sum(item.err_k for item in errors) / len(errors),
        "avg_err_v": sum(item.err_v for item in errors) / len(errors),
        "max_err_kv": max(item.err_kv for item in errors),
        "cache_ratio": errors[0].cache_ratio,
        "cache_reduction": errors[0].cache_reduction,
    }
    (out_dir / "summary.json").write_text(json.dumps(avg, indent=2), encoding="utf-8")


def print_rank_table(all_errors: dict[int, list[LayerReconstructionError]]) -> None:
    print("| rank | cache ratio | cache reduction | avg err_kv | avg err_k | avg err_v | max err_kv |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for rank, errors in sorted(all_errors.items()):
        avg_err_kv = sum(item.err_kv for item in errors) / len(errors)
        avg_err_k = sum(item.err_k for item in errors) / len(errors)
        avg_err_v = sum(item.err_v for item in errors) / len(errors)
        max_err_kv = max(item.err_kv for item in errors)
        print(
            f"| {rank} | {errors[0].cache_ratio:.4f} | {errors[0].cache_reduction:.2f}x "
            f"| {avg_err_kv:.6f} | {avg_err_k:.6f} | {avg_err_v:.6f} | {max_err_kv:.6f} |"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step1: GPT-2 naive joint SVD factorization of K/V projections."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Local GPT-2 model directory.",
    )
    parser.add_argument(
        "--ranks",
        type=parse_rank_list,
        default=parse_rank_list("128"),
        help="Comma-separated ranks, e.g. 64,128,256.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root. Rank directories are created under this path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model_path.resolve()
    output_root = args.output_root.resolve()

    print(f"loading GPT-2 from: {model_path}")
    model = load_gpt2(model_path)
    print(
        f"model_type={model.config.model_type}, layers={model.config.n_layer}, "
        f"hidden_size={model.config.n_embd}, heads={model.config.n_head}"
    )

    all_errors: dict[int, list[LayerReconstructionError]] = {}
    for rank in args.ranks:
        print(f"\nrunning naive SVD KV factorization, rank={rank}")
        errors = run_for_rank(model=model, rank=rank, output_root=output_root)
        all_errors[rank] = errors
        print(f"saved: {output_root / f'gpt2_svd_rank{rank}'}")

    print()
    print_rank_table(all_errors)


if __name__ == "__main__":
    main()
