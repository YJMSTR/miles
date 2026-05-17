"""Stage-by-stage CUDA debug for DSv4 TileLang sparse MLA backward.

This script is single-process/single-GPU and does not initialize distributed,
NCCL, dataloaders, or training entrypoints.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import torch

from miles_plugins.models.deepseek_v4.ops.kernel.tilelang_sparse_mla import sparse_attn_tilelang
from miles_plugins.models.deepseek_v4.ops.kernel.tilelang_sparse_mla_fwd import sparse_mqa_fwd_interface
from miles_plugins.models.deepseek_v4.ops.kernel.tilelang_sparse_mla_bwd_debug import (
    sparse_mqa_bwd_stages_debug_interface,
)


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


def tensor_stats(name: str, tensor: torch.Tensor | None, sample: int = 8) -> None:
    if tensor is None:
        print(f"{name}: None")
        return
    x = tensor.detach()
    finite = torch.isfinite(x)
    nan = torch.isnan(x)
    inf = torch.isinf(x)
    finite_count = int(finite.sum().item())
    total = x.numel()
    if finite_count:
        finite_values = x[finite].float()
        max_abs = finite_values.abs().max().item()
        min_val = finite_values.min().item()
        max_val = finite_values.max().item()
    else:
        max_abs = float("nan")
        min_val = float("nan")
        max_val = float("nan")
    print(
        f"{name}: shape={tuple(x.shape)} dtype={x.dtype} finite_all={bool(finite.all().item())} "
        f"finite={finite_count}/{total} nan={int(nan.sum().item())} inf={int(inf.sum().item())} "
        f"min_finite={min_val:.6e} max_finite={max_val:.6e} max_abs_finite={max_abs:.6e}"
    )
    flat = x.flatten()
    if flat.numel():
        print(f"{name}: sample={flat[:sample].float().detach().cpu().tolist()}")


def make_inputs(cfg: CaseConfig, device: str):
    q = torch.randn(cfg.batch, cfg.seqlen, cfg.heads, cfg.dim, device=device, dtype=torch.bfloat16)
    kv = torch.randn(cfg.batch, cfg.seqlen_kv, cfg.dim, device=device, dtype=torch.bfloat16)
    attn_sink = torch.randn(cfg.heads, device=device, dtype=torch.float32)
    topk_idxs = torch.stack(
        [torch.stack([torch.randperm(cfg.seqlen_kv, device=device)[: cfg.topk] for _ in range(cfg.seqlen)]) for _ in range(cfg.batch)]
    ).to(torch.int32)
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
    return numerator / (sum_exp + sink_term).unsqueeze(-1)


def ref_forward_delta(q, kv, attn_sink, topk_idxs, sm_scale, do):
    out = ref_dense_attn(q, kv, attn_sink, topk_idxs, sm_scale)
    delta = (out * do.float()).sum(dim=-1)
    return out, delta


def run_debug(cfg: CaseConfig, device: str) -> None:
    print("\n" + "=" * 100)
    print(f"DEBUG {cfg.name}: B={cfg.batch} S={cfg.seqlen} H={cfg.heads} D={cfg.dim} S_kv={cfg.seqlen_kv} topk={cfg.topk} partial_invalid={cfg.partial_invalid}")
    print("=" * 100)
    q, kv, attn_sink, topk_idxs = make_inputs(cfg, device)
    do = torch.ones_like(q)
    sm_scale = (1.0 / cfg.dim) ** 0.5

    tensor_stats("q", q)
    tensor_stats("kv", kv)
    tensor_stats("do", do)
    tensor_stats("attn_sink", attn_sink)
    tensor_stats("topk_idxs.float", topk_idxs.float())

    ref_o, ref_delta = ref_forward_delta(q, kv, attn_sink, topk_idxs, sm_scale, do)
    tl_o, lse = sparse_mqa_fwd_interface(q, kv, attn_sink, topk_idxs, sm_scale=sm_scale)
    delta = (tl_o.float() * do.float()).sum(dim=-1).contiguous()
    torch.cuda.synchronize()

    tensor_stats("ref_o", ref_o)
    tensor_stats("tl_o", tl_o)
    tensor_stats("lse", lse)
    tensor_stats("ref_delta", ref_delta)
    tensor_stats("tl_delta_python", delta)
    tensor_stats("delta_diff", delta - ref_delta)

    p_debug, dp_debug, dq_debug, dkv_pre_atomic_debug = sparse_mqa_bwd_stages_debug_interface(
        q, kv, attn_sink, do.contiguous(), topk_idxs, lse, delta, sm_scale=sm_scale
    )
    torch.cuda.synchronize()

    tensor_stats("P_debug", p_debug)
    tensor_stats("dP_debug", dp_debug)
    tensor_stats("dQ_debug_pre_copy", dq_debug)
    tensor_stats("dKV_pre_atomic_debug", dkv_pre_atomic_debug)
    tensor_stats("P_debug_s0", p_debug[:, 0])
    tensor_stats("dP_debug_s0", dp_debug[:, 0])
    tensor_stats("dQ_debug_s0", dq_debug[:, 0])
    tensor_stats("dKV_pre_atomic_debug_s0", dkv_pre_atomic_debug[:, 0])

    q_tl = q.detach().clone().requires_grad_(True)
    kv_tl = kv.detach().clone().requires_grad_(True)
    sink_tl = attn_sink.detach().clone().requires_grad_(True)
    autograd_o = sparse_attn_tilelang(q_tl, kv_tl, sink_tl, topk_idxs, sm_scale)
    autograd_o.backward(do)
    torch.cuda.synchronize()
    tensor_stats("autograd_tl_dq", q_tl.grad)
    tensor_stats("autograd_tl_dkv", kv_tl.grad)
    tensor_stats("autograd_tl_dsink", sink_tl.grad)


def available_cases() -> dict[str, CaseConfig]:
    return {
        "valid_h16_do_ones": CaseConfig("valid_h16_do_ones", 1, 128, 16, 512, 160, 64),
        "partial_invalid_h16_do_ones": CaseConfig("partial_invalid_h16_do_ones", 1, 128, 16, 512, 160, 64, True),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=available_cases().keys(), default="valid_h16_do_ones")
    parser.add_argument("--seed", type=int, default=20260517)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    print(f"torch.cuda.device_count()={torch.cuda.device_count()}")
    if torch.cuda.device_count() != 1:
        print("WARNING: expected exactly one visible GPU")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    run_debug(available_cases()[args.case], "cuda")


if __name__ == "__main__":
    main()
