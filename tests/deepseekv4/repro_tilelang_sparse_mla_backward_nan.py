"""Minimal reproducer for DeepSeek-V4 TileLang sparse MLA backward NaN/Inf.

This script is intentionally single-process and single-GPU. It does not import
or initialize torch.distributed, NCCL, dataloaders, or training entrypoints.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import torch

from miles_plugins.models.deepseek_v4.ops.kernel.tilelang_sparse_mla import sparse_attn_tilelang


@dataclass(frozen=True)
class CaseConfig:
    name: str
    batch: int
    seqlen: int
    heads: int
    dim: int
    seqlen_kv: int
    topk: int
    partial_invalid: bool = False
    random_do: bool = False


def tensor_stats(name: str, tensor: torch.Tensor | None) -> dict[str, object]:
    if tensor is None:
        stats = {"name": name, "present": False}
        print(f"{name}: None")
        return stats

    detached = tensor.detach()
    finite = torch.isfinite(detached)
    nan = torch.isnan(detached)
    inf = torch.isinf(detached)
    finite_count = int(finite.sum().item())
    total = detached.numel()
    if finite_count:
        max_abs = detached[finite].float().abs().max().item()
    else:
        max_abs = float("nan")
    stats = {
        "name": name,
        "present": True,
        "shape": tuple(detached.shape),
        "dtype": str(detached.dtype),
        "finite_all": bool(finite.all().item()),
        "finite_count": finite_count,
        "total": total,
        "nan_count": int(nan.sum().item()),
        "inf_count": int(inf.sum().item()),
        "max_abs_finite": max_abs,
    }
    print(
        f"{name}: shape={stats['shape']} dtype={stats['dtype']} "
        f"finite_all={stats['finite_all']} finite={finite_count}/{total} "
        f"nan={stats['nan_count']} inf={stats['inf_count']} max_abs_finite={max_abs:.6e}"
    )
    return stats


def make_inputs(cfg: CaseConfig, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q = torch.randn(cfg.batch, cfg.seqlen, cfg.heads, cfg.dim, device=device, dtype=torch.bfloat16)
    kv = torch.randn(cfg.batch, cfg.seqlen_kv, cfg.dim, device=device, dtype=torch.bfloat16)
    attn_sink = torch.randn(cfg.heads, device=device, dtype=torch.float32)

    rows = []
    for _ in range(cfg.batch):
        rows.append(torch.stack([torch.randperm(cfg.seqlen_kv, device=device)[: cfg.topk] for _ in range(cfg.seqlen)]))
    topk_idxs = torch.stack(rows).to(torch.int32).contiguous()

    if cfg.partial_invalid:
        topk_idxs[:, :, cfg.topk * 3 // 4 :] = -1

    return q.contiguous(), kv.contiguous(), attn_sink.contiguous(), topk_idxs.contiguous()


def ref_dense_attn(q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, sm_scale: float):
    q = q.float()
    kv = kv.float()
    batch, seqlen, heads, _ = q.shape
    seqlen_kv = kv.shape[1]
    topk = topk_idxs.shape[-1]

    attn_mask = torch.zeros(batch, seqlen, seqlen_kv, device=q.device, dtype=torch.bool)
    batch_idx = torch.arange(batch, device=q.device).view(batch, 1, 1).expand(batch, seqlen, topk)
    seq_idx = torch.arange(seqlen, device=q.device).view(1, seqlen, 1).expand(batch, seqlen, topk)
    valid_mask = topk_idxs != -1
    attn_mask[batch_idx[valid_mask], seq_idx[valid_mask], topk_idxs[valid_mask].long()] = True

    scores = torch.einsum("bmhd,bnd->bmhn", q, kv) * sm_scale
    scores = scores.masked_fill(~attn_mask.unsqueeze(2), float("-inf"))
    scores_max = scores.max(dim=-1, keepdim=True).values.clamp(min=-1e30)
    exp_scores = torch.exp(scores - scores_max)
    numerator = torch.einsum("bmhn,bnd->bmhd", exp_scores, kv)
    sum_exp = exp_scores.sum(dim=-1)
    sink_term = torch.exp(attn_sink.view(1, 1, heads) - scores_max.squeeze(-1))
    denominator = sum_exp + sink_term
    return numerator / denominator.unsqueeze(-1)


def ref_dense_attn_with_grad(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    sm_scale: float,
    do: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_ref = q.detach().clone().float().requires_grad_(True)
    kv_ref = kv.detach().clone().float().requires_grad_(True)
    sink_ref = attn_sink.detach().clone().requires_grad_(True)
    out = ref_dense_attn(q_ref, kv_ref, sink_ref, topk_idxs, sm_scale)
    out.backward(do.float())
    return out.detach(), q_ref.grad.detach(), kv_ref.grad.detach(), sink_ref.grad.detach()


def compare_finite(name: str, ref: torch.Tensor, tl: torch.Tensor | None) -> None:
    if tl is None:
        print(f"{name}: TileLang tensor is None")
        return
    ref_f = ref.detach().float()
    tl_f = tl.detach().float()
    finite_pair = torch.isfinite(ref_f) & torch.isfinite(tl_f)
    if finite_pair.any():
        max_abs_diff = (ref_f[finite_pair] - tl_f[finite_pair]).abs().max().item()
        mean_abs_diff = (ref_f[finite_pair] - tl_f[finite_pair]).abs().mean().item()
    else:
        max_abs_diff = float("nan")
        mean_abs_diff = float("nan")
    print(f"{name}: finite_pair_diff max_abs={max_abs_diff:.6e} mean_abs={mean_abs_diff:.6e}")


def run_case(cfg: CaseConfig, device: str) -> None:
    print("\n" + "=" * 100)
    print(f"CASE {cfg.name}: B={cfg.batch} S={cfg.seqlen} H={cfg.heads} D={cfg.dim} S_kv={cfg.seqlen_kv} topk={cfg.topk} partial_invalid={cfg.partial_invalid} random_do={cfg.random_do}")
    print("=" * 100)

    q_base, kv_base, sink_base, topk_idxs = make_inputs(cfg, device)
    sm_scale = (1.0 / cfg.dim) ** 0.5

    do = torch.randn_like(q_base) if cfg.random_do else torch.ones_like(q_base)

    ref_o, ref_dq, ref_dkv, ref_dsink = ref_dense_attn_with_grad(q_base, kv_base, sink_base, topk_idxs, sm_scale, do)

    q_tl = q_base.detach().clone().requires_grad_(True)
    kv_tl = kv_base.detach().clone().requires_grad_(True)
    sink_tl = sink_base.detach().clone().requires_grad_(True)

    tl_o = sparse_attn_tilelang(q_tl, kv_tl, sink_tl, topk_idxs, sm_scale)
    tl_o.backward(do)
    torch.cuda.synchronize()

    tensor_stats("ref_o", ref_o)
    tensor_stats("tl_o", tl_o)
    compare_finite("output", ref_o, tl_o)

    tensor_stats("ref_dq", ref_dq)
    tensor_stats("tl_dq", q_tl.grad)
    compare_finite("dQ", ref_dq, q_tl.grad)

    tensor_stats("ref_dkv", ref_dkv)
    tensor_stats("tl_dkv", kv_tl.grad)
    compare_finite("dKV", ref_dkv, kv_tl.grad)

    tensor_stats("ref_dsink", ref_dsink)
    tensor_stats("tl_dsink", sink_tl.grad)
    compare_finite("dAttnSink", ref_dsink, sink_tl.grad)

    tensor_stats("ref_dkv_last_row", ref_dkv[:, -1, :])
    tensor_stats("tl_dkv_last_row", kv_tl.grad[:, -1, :] if kv_tl.grad is not None else None)


def available_cases() -> dict[str, CaseConfig]:
    return {
        "valid_h8_do_ones": CaseConfig("valid_h8_do_ones", 1, 128, 8, 512, 160, 64),
        "partial_invalid_h8_do_ones": CaseConfig(
            "partial_invalid_h8_do_ones", 1, 128, 8, 512, 160, 64, partial_invalid=True
        ),
        "valid_h16_do_ones": CaseConfig("valid_h16_do_ones", 1, 128, 16, 512, 160, 64),
        "partial_invalid_h16_do_ones": CaseConfig(
            "partial_invalid_h16_do_ones", 1, 128, 16, 512, 160, 64, partial_invalid=True
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *available_cases().keys()], default="all")
    parser.add_argument("--seed", type=int, default=20260517)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for TileLang sparse MLA reproducer")

    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    print(f"torch.cuda.device_count()={torch.cuda.device_count()}")
    if torch.cuda.device_count() != 1:
        print("WARNING: expected exactly one visible GPU for this reproducer")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"

    cases = available_cases()
    selected = cases.values() if args.case == "all" else [cases[args.case]]
    for cfg in selected:
        run_case(cfg, device)


if __name__ == "__main__":
    main()
