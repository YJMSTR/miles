"""Minimal TileLang shared-memory-merge + atomic reproducer.

This script is intended for TileLang maintainers. It is single-process and
single-GPU only: it does not initialize distributed, NCCL, dataloaders, or any
training entrypoint.

Expected observation on the affected TileLang build:
- merge + skip_atomic stays finite.
- merge + atomic_addx4 produces NaN/Inf in the atomic writeback result.
- no_merge + atomic_addx4 stays finite.

Run from the miles repo copy, for example:
    CUDA_VISIBLE_DEVICES=7 python tests/deepseekv4/tilelang_shared_merge_atomic_min_repro.py
"""

import os

import tilelang
import torch
from tilelang import language as T

from miles_plugins.models.deepseek_v4.ops.kernel.tilelang_sparse_mla_fwd import sparse_mqa_fwd_interface


B = 1
S = 128
H = 16
D = 512
S_KV = 160
TOPK = 64
BLOCK_SIZE = 32
THREADS = 128
SEED = 20260517


def pass_configs(enable_merge: bool):
    configs = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
    if enable_merge:
        configs[tilelang.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE] = True
    return configs


@tilelang.jit(out_idx=[-4, -3, -2, -1], pass_configs=pass_configs(True))
def writeback_kernel_merge(
    mode,
    sm_scale=None,
    indices_dtype=T.int32,
    dtype=T.bfloat16,
    accum_dtype=T.float32,
):
    return writeback_kernel_impl(mode, sm_scale, indices_dtype, dtype, accum_dtype)


@tilelang.jit(out_idx=[-4, -3, -2, -1], pass_configs=pass_configs(False))
def writeback_kernel_no_merge(
    mode,
    sm_scale=None,
    indices_dtype=T.int32,
    dtype=T.bfloat16,
    accum_dtype=T.float32,
):
    return writeback_kernel_impl(mode, sm_scale, indices_dtype, dtype, accum_dtype)


def writeback_kernel_impl(
    mode,
    sm_scale=None,
    indices_dtype=T.int32,
    dtype=T.bfloat16,
    accum_dtype=T.float32,
):
    assert TOPK % BLOCK_SIZE == 0
    assert dtype == T.bfloat16
    assert accum_dtype == T.float32

    if sm_scale is None:
        sm_scale = D ** (-0.5)
    sm_scale_mul_reciprocal_log2 = sm_scale * 1.44269504

    q_shape = [B, S, H, D]
    kv_shape = [B, S_KV, D]
    indices_shape = [B, S, TOPK]
    delta_shape = [B, S, H]
    lse_shape = [B, S, H]
    attn_sink_shape = [H]
    dkv_pre_shape = [B, S, TOPK, D]

    block_H = 16
    BS = BLOCK_SIZE
    NS = tilelang.cdiv(TOPK, BLOCK_SIZE)
    split_store = 2

    @T.prim_func
    def kernel(
        Q: T.Tensor(q_shape, dtype),
        KV: T.Tensor(kv_shape, dtype),
        dO: T.Tensor(q_shape, dtype),
        AttnSink: T.Tensor(attn_sink_shape, accum_dtype),
        Indices: T.Tensor(indices_shape, indices_dtype),
        Lse: T.Tensor(lse_shape, accum_dtype),
        Delta: T.Tensor(delta_shape, accum_dtype),
        dKV_atomic: T.Tensor(kv_shape, accum_dtype),
        dQ_direct_fp32: T.Tensor(q_shape, accum_dtype),
        dQ_via_shared_bf16: T.Tensor(q_shape, dtype),
        dKV_pre_atomic: T.Tensor(dkv_pre_shape, accum_dtype),
        dKV_dense_atomic: T.Tensor(dkv_pre_shape, accum_dtype),
    ):
        with T.Kernel(S, B, 1, threads=THREADS) as (s_i, by, bz):
            Q_shared = T.alloc_shared([block_H, D], dtype)
            KV_shared = T.alloc_shared([BS, D], dtype)
            dO_shared = T.alloc_shared([block_H, D], dtype)
            mask = T.alloc_fragment([BS], "bool")

            P_shared_cast = T.alloc_shared([block_H, BS], dtype)
            dP_shared_cast = T.alloc_shared([block_H, BS], dtype)
            dQ_shared = T.alloc_shared([block_H, D], dtype)
            acc_dkv_shared = T.alloc_shared([BS // split_store, D], accum_dtype)

            acc_p = T.alloc_fragment([block_H, BS], accum_dtype)
            acc_dp = T.alloc_fragment([block_H, BS], accum_dtype)
            acc_dq = T.alloc_fragment([block_H, D], accum_dtype)
            acc_dkv = T.alloc_fragment([BS, D], accum_dtype)

            T.copy(Q[by, s_i, :, :D], Q_shared)
            T.copy(dO[by, s_i, :, :D], dO_shared)
            T.clear(acc_dq)

            for i_i in T.Pipelined(NS, num_stages=0):
                for bi_i in T.Parallel(BS):
                    mask[bi_i] = Indices[by, s_i, i_i * BS + bi_i] != -1

                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_p[h_i, bi_i] = T.if_then_else(mask[bi_i], 0, -T.infinity(acc_p.dtype))

                for bi_i, d_i in T.Parallel(BS, D):
                    KV_shared[bi_i, d_i] = KV[by, Indices[by, s_i, i_i * BS + bi_i], d_i]

                T.gemm(Q_shared, KV_shared, acc_p, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)

                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_p[h_i, bi_i] = T.exp2(
                        acc_p[h_i, bi_i] * sm_scale_mul_reciprocal_log2 - Lse[by, s_i, h_i]
                    )

                T.copy(acc_p, P_shared_cast)
                T.gemm(
                    dO_shared,
                    KV_shared,
                    acc_dp,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullCol,
                    clear_accum=True,
                )

                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_dp[h_i, bi_i] = acc_p[h_i, bi_i] * (acc_dp[h_i, bi_i] - Delta[by, s_i, h_i]) * sm_scale

                T.copy(acc_dp, dP_shared_cast)
                T.gemm(dP_shared_cast, KV_shared, acc_dq, policy=T.GemmWarpPolicy.FullCol)

                T.gemm(
                    dP_shared_cast,
                    Q_shared,
                    acc_dkv,
                    transpose_A=True,
                    policy=T.GemmWarpPolicy.FullCol,
                    clear_accum=True,
                )
                T.gemm(P_shared_cast, dO_shared, acc_dkv, transpose_A=True, policy=T.GemmWarpPolicy.FullCol)

                for bi_i, d_i in T.Parallel(BS, D):
                    dKV_pre_atomic[by, s_i, i_i * BS + bi_i, d_i] = acc_dkv[bi_i, d_i]

                if mode == 1:
                    for s in range(split_store):
                        for bi_i, d_i in T.Parallel(BS, D):
                            if bi_i < BS // split_store:
                                acc_dkv_shared[bi_i, d_i] = acc_dkv[bi_i + s * (BS // split_store), d_i]

                        for bi_i, d_i in T.Parallel(BS // split_store, D // 4):
                            T.atomic_addx4(
                                dKV_dense_atomic[by, s_i, i_i * BS + bi_i + s * (BS // split_store), d_i * 4],
                                acc_dkv_shared[bi_i, d_i * 4],
                            )
                elif mode == 2:
                    for s in range(split_store):
                        for bi_i, d_i in T.Parallel(BS, D):
                            if bi_i < BS // split_store:
                                acc_dkv_shared[bi_i, d_i] = acc_dkv[bi_i + s * (BS // split_store), d_i]

                        for bi_i, d_i in T.Parallel(BS // split_store, D // 4):
                            T.atomic_addx4(
                                dKV_atomic[
                                    by,
                                    Indices[by, s_i, i_i * BS + bi_i + s * (BS // split_store)],
                                    d_i * 4,
                                ],
                                acc_dkv_shared[bi_i, d_i * 4],
                            )

            for h_i, d_i in T.Parallel(block_H, D):
                dQ_direct_fp32[by, s_i, h_i, d_i] = acc_dq[h_i, d_i]
            T.copy(acc_dq, dQ_shared)
            T.copy(dQ_shared, dQ_via_shared_bf16[by, s_i, :, :D])

    return kernel


def tensor_stats(name: str, tensor: torch.Tensor) -> dict[str, object]:
    x = tensor.detach()
    finite = torch.isfinite(x)
    nan = torch.isnan(x)
    inf = torch.isinf(x)
    finite_count = int(finite.sum().item())
    total = x.numel()
    if finite_count:
        values = x[finite].float()
        min_finite = values.min().item()
        max_finite = values.max().item()
        max_abs_finite = values.abs().max().item()
    else:
        min_finite = float("nan")
        max_finite = float("nan")
        max_abs_finite = float("nan")
    result = {
        "finite_all": bool(finite.all().item()),
        "finite": finite_count,
        "total": total,
        "nan": int(nan.sum().item()),
        "inf": int(inf.sum().item()),
        "min_finite": min_finite,
        "max_finite": max_finite,
        "max_abs_finite": max_abs_finite,
    }
    print(
        f"{name}: shape={tuple(x.shape)} dtype={x.dtype} finite_all={result['finite_all']} "
        f"finite={finite_count}/{total} nan={result['nan']} inf={result['inf']} "
        f"min_finite={min_finite:.6e} max_finite={max_finite:.6e} max_abs_finite={max_abs_finite:.6e}"
    )
    print(f"{name}: sample={x.flatten()[:8].float().detach().cpu().tolist()}")
    return result


def make_inputs(device: str):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    q = torch.randn(B, S, H, D, device=device, dtype=torch.bfloat16).contiguous()
    kv = torch.randn(B, S_KV, D, device=device, dtype=torch.bfloat16).contiguous()
    attn_sink = torch.randn(H, device=device, dtype=torch.float32).contiguous()
    topk_idxs = torch.stack(
        [torch.stack([torch.randperm(S_KV, device=device)[:TOPK] for _ in range(S)]) for _ in range(B)]
    ).to(torch.int32).contiguous()
    do = torch.ones_like(q).contiguous()
    return q, kv, attn_sink, topk_idxs, do


def run_case(label: str, enable_merge: bool, mode: str, q, kv, attn_sink, topk_idxs, do, lse, delta, sm_scale):
    mode_map = {"skip_atomic": 0, "atomic_dense_debug": 1, "atomic_addx4": 2}
    kernel_factory = writeback_kernel_merge if enable_merge else writeback_kernel_no_merge
    kernel = kernel_factory(mode_map[mode], sm_scale)
    dkv_atomic = torch.zeros_like(kv, dtype=torch.float32)
    dq_direct, dq_via_shared, dkv_pre_atomic, dkv_dense_atomic = kernel(
        q, kv, do, attn_sink, topk_idxs, lse, delta, dkv_atomic
    )
    torch.cuda.synchronize()

    print("\n" + "=" * 100)
    print(f"CASE {label}: enable_merge={enable_merge} mode={mode}")
    print("=" * 100)
    dq_stats = tensor_stats(f"{label}.dq_direct_fp32", dq_direct)
    tensor_stats(f"{label}.dq_via_shared_bf16", dq_via_shared)
    pre_stats = tensor_stats(f"{label}.dkv_pre_atomic_fp32", dkv_pre_atomic)
    atomic_stats = tensor_stats(f"{label}.dkv_atomic_fp32", dkv_atomic)
    dense_stats = tensor_stats(f"{label}.dkv_dense_atomic_fp32", dkv_dense_atomic)
    return {
        "dq": dq_stats,
        "dkv_pre_atomic": pre_stats,
        "dkv_atomic": atomic_stats,
        "dkv_dense_atomic": dense_stats,
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    print(f"torch.cuda.device_count()={torch.cuda.device_count()}")
    print(f"shape: B={B} S={S} H={H} D={D} S_KV={S_KV} TOPK={TOPK}")
    if torch.cuda.device_count() != 1:
        print("WARNING: expected exactly one visible GPU for this minimal reproducer")

    q, kv, attn_sink, topk_idxs, do = make_inputs("cuda")
    sm_scale = D ** -0.5

    tl_o, lse = sparse_mqa_fwd_interface(q, kv, attn_sink, topk_idxs, sm_scale=sm_scale)
    delta = (tl_o.float() * do.float()).sum(dim=-1).contiguous()
    torch.cuda.synchronize()

    print("\nINPUT / FORWARD STATS")
    tensor_stats("q", q)
    tensor_stats("kv", kv)
    tensor_stats("attn_sink", attn_sink)
    tensor_stats("tl_o", tl_o)
    tensor_stats("lse", lse)
    tensor_stats("delta", delta)

    merge_skip = run_case(
        "merge_skip_atomic", True, "skip_atomic", q, kv, attn_sink, topk_idxs, do, lse, delta, sm_scale
    )
    merge_atomic = run_case(
        "merge_atomic_addx4", True, "atomic_addx4", q, kv, attn_sink, topk_idxs, do, lse, delta, sm_scale
    )
    no_merge_atomic = run_case(
        "no_merge_atomic_addx4", False, "atomic_addx4", q, kv, attn_sink, topk_idxs, do, lse, delta, sm_scale
    )

    observed = (
        merge_skip["dkv_pre_atomic"]["finite_all"]
        and not merge_atomic["dkv_atomic"]["finite_all"]
        and no_merge_atomic["dkv_atomic"]["finite_all"]
    )
    print("\nSUMMARY")
    print(f"merge + skip_atomic dKV pre-atomic finite: {merge_skip['dkv_pre_atomic']['finite_all']}")
    print(f"merge + atomic_addx4 dKV atomic finite: {merge_atomic['dkv_atomic']['finite_all']}")
    print(f"no_merge + atomic_addx4 dKV atomic finite: {no_merge_atomic['dkv_atomic']['finite_all']}")
    if observed:
        print("CONCLUSION: reproduced. NaN/Inf appears only when aggressive shared memory merge is enabled together with atomic_addx4 writeback.")
    else:
        print("CONCLUSION: expected pattern was not fully reproduced on this build; inspect the per-tensor stats above.")


if __name__ == "__main__":
    main()
