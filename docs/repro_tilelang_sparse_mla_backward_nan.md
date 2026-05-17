# DSv4 TileLang Sparse MLA Backward NaN/Inf Reproducer

## 背景

本文档只关注 TileLang kernel 本身的 NaN/Inf 复现和定位。

假设当前工作目录是包含 `miles_plugins/`、`tests/`、`docs/` 的仓库根目录。

## 为什么要做这个 reproducer

要复现和定位的现象是 DSv4 TileLang sparse MLA backward 中的非有限值：

```text
forward 输出无 NaN/Inf；
dQ backward 出现 NaN/Inf；
dKV backward 出现 NaN；
dAttnSink backward 保持 finite；
partial invalid indices 下 dKV 最后一行可能被污染。
```

这个 reproducer 只保留 TileLang sparse MLA kernel、小 shape torch 输入、以及显式 finite/NaN/Inf 检查，用于判断 NaN/Inf 是否由 TileLang backward kernel 的实现或编译 pass 触发。

## 要复现的问题

### A. backward 的 dQ/dKV 出现 NaN/Inf

最小 shape：

```text
B=1, S=128, H=8, D=512, S_kv=160, topk=64
```

预期关注：

```text
tl_o 是否 finite
tl_dq 是否出现 NaN/Inf
tl_dkv 是否出现 NaN/Inf
tl_dsink 是否仍 finite
```

### B. partial `-1` invalid index 污染 `dKV[-1]`

构造：

```python
topk_idxs[:, :, topk * 3 // 4:] = -1
```

预期关注：

```text
tl_dkv_last_row 是否出现 NaN/Inf 或异常大值
```

这对应 kernel 中 `Indices == -1` 只用于 mask，但仍被用于 KV 读取和 dKV atomic 写入。

### C. `HH<16` padded head 风险

backward kernel 中会计算：

```python
padded_H = max(tilelang.math.next_power_of_2(H), 16)
block_H = min(64, padded_H)
```

当 `H=8` 时，`block_H=16`，kernel 可能访问真实 head 维以外的数据。reproducer 同时提供 H=8 和 H=16 case，用于区分：

- H=8 全 valid 也异常：更指向 padded head 越界风险。
- H=16 partial invalid 仍污染 `dKV[-1]`：更指向 invalid index 是独立 bug。

## 关键文件

Reproducer 脚本：

```text
tests/deepseekv4/repro_tilelang_sparse_mla_backward_nan.py
```

Staged debug 脚本：

```text
tests/deepseekv4/debug_tilelang_sparse_mla_backward_stages.py
miles_plugins/models/deepseek_v4/ops/kernel/tilelang_sparse_mla_bwd_debug.py
```

被测 TileLang sparse MLA 算子：

```text
miles_plugins/models/deepseek_v4/ops/kernel/tilelang_sparse_mla.py
miles_plugins/models/deepseek_v4/ops/kernel/tilelang_sparse_mla_fwd.py
miles_plugins/models/deepseek_v4/ops/kernel/tilelang_sparse_mla_bwd.py
```

## 高风险代码位置

### invalid index 仍读 KV

Forward：

```text
miles_plugins/models/deepseek_v4/ops/kernel/tilelang_sparse_mla_fwd.py:101-109
```

Backward：

```text
miles_plugins/models/deepseek_v4/ops/kernel/tilelang_sparse_mla_bwd.py:161-169
```

问题：`mask = Indices != -1` 后，仍无条件读取：

```python
KV[by, Indices[...], d_i]
```

### invalid index 仍 atomic add 到 dKV

```text
miles_plugins/models/deepseek_v4/ops/kernel/tilelang_sparse_mla_bwd.py:207-221
```

问题：`Indices == -1` 时仍可能执行：

```python
T.atomic_addx4(dKV[by, Indices[...], d_i * 4], ...)
```

这会污染 `dKV[-1]` 或触发非法/未定义写入。

### H H<16 padded head 风险

```text
miles_plugins/models/deepseek_v4/ops/kernel/tilelang_sparse_mla_bwd.py:118-125
miles_plugins/models/deepseek_v4/ops/kernel/tilelang_sparse_mla_bwd.py:156-157
miles_plugins/models/deepseek_v4/ops/kernel/tilelang_sparse_mla_bwd.py:174-188
miles_plugins/models/deepseek_v4/ops/kernel/tilelang_sparse_mla_bwd.py:223-235
```

当真实 `H=8` 时，kernel 可能按 `block_H=16` 读写 `Q/dO/Lse/Delta/dQ/dAttnSink`。

### 测试断言可能漏检 NaN/Inf

```text
tests/deepseekv4/test_v4_tilelang_sparse_mla.py:53-79
tests/deepseekv4/test_v4_tilelang_sparse_mla.py:343-354
tests/deepseekv4/test_v4_tilelang_sparse_mla.py:362-379
```

原测试主要 assert `rel_diff`。若 target 含 NaN，`compute_diff` 可能把 `rel_diff` 误算为 0，因此本 reproducer 显式打印 `isfinite/isnan/isinf`。

## 运行命令

```bash
cd <miles-repo-root>
PYTHON_BIN=${PYTHON_BIN:-python}
SITE_PACKAGES=$($PYTHON_BIN -c "import site; print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SITE_PACKAGES/nvidia/nvshmem/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} $PYTHON_BIN tests/deepseekv4/repro_tilelang_sparse_mla_backward_nan.py --case all
```

只跑单个 case：

```bash
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} $PYTHON_BIN tests/deepseekv4/repro_tilelang_sparse_mla_backward_nan.py --case partial_invalid_h16_do_ones
```

Staged debug：

```bash
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} $PYTHON_BIN tests/deepseekv4/debug_tilelang_sparse_mla_backward_stages.py --case valid_h16_do_ones
```

## 输出如何解读

重点看这些行：

```text
tl_o: finite_all=...
tl_dq: finite_all=... nan=... inf=...
tl_dkv: finite_all=... nan=... inf=...
tl_dsink: finite_all=... nan=... inf=...
tl_dkv_last_row: finite_all=... nan=... inf=...
```

如果 `tl_o` finite 但 `tl_dq/tl_dkv` 非 finite，说明问题在 backward 路径。

如果 `partial_invalid_*` 中 `tl_dkv_last_row` 非 finite 或异常大，说明 `Indices == -1` 写入/污染 `dKV[-1]`。

如果 `valid_h8_do_ones` 异常而 `valid_h16_do_ones` 更正常，说明 `HH<16` padded head 风险很高。

## Staged CUDA debug 结果

Case：

```text
B=1, S=128, H=16, D=512, S_kv=160, topk=64, partial_invalid=False, do=ones
```

关键中间结果：

```text
q/kv/do/attn_sink/topk: 全 finite
tl_o: 全 finite
lse: 全 finite
Delta = sum(tl_o * do): 全 finite
delta_diff vs reference: max_abs ~= 3.70e-2
P_debug: 全 finite, max_abs ~= 5.60e-1
dP_debug: 全 finite, max_abs ~= 4.67e-1
dQ_debug_pre_copy: 全 finite, max_abs ~= 1.55
dKV_pre_atomic_debug: 全 finite, max_abs ~= 2.24
```

但同一输入调用原始 autograd backward 后：

```text
autograd_tl_dq: finite=0/1048576, nan=1048562, inf=14
autograd_tl_dkv: finite=0/81920, nan=81920, inf=0
autograd_tl_dsink: 全 finite
```

定位结论：

- forward、LSE、Python Delta、P、dP、dQ pre-copy、dKV pre-atomic 都是 finite。
- NaN/Inf 没有出现在 softmax P 或 dP 阶段。
- NaN/Inf 也没有出现在 dQ/dKV 的 GEMM 累积结果本身。
- 原始 backward 的最终 `dq/dkv` 非 finite，更像发生在输出写回路径、atomic 写回路径、postprocess/copy、或原始 bwd kernel 与 debug kernel 的细微差异中。
- 下一步应重点检查原始 backward 中：
  - `T.copy(acc_dq, dQ_shared)` + `T.copy(dQ_shared, dQ[...])`
  - `T.atomic_addx4(dKV[...], acc_dkv_shared[...])`
  - `postprocess_kernel` 的 dKV fp32 到 bf16 copy
  - `@tilelang.jit(out_idx=[-3])` 输出别名/返回约定

## Writeback CUDA debug 结果

新增 writeback debug 文件：

```text
tests/deepseekv4/debug_tilelang_sparse_mla_writeback.py
```

运行命令：

```bash
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} $PYTHON_BIN tests/deepseekv4/debug_tilelang_sparse_mla_writeback.py --case valid_h16_do_ones
```

Case：

```text
B=1, S=128, H=16, D=512, S_kv=160, topk=64, partial_invalid=False, do=ones
```

关键结果：

```text
tl_o/lse/delta: 全 finite

dq_direct_fp32: finite=0/1048576, nan=1048562, inf=14
dq_via_shared_bf16: finite=0/1048576, nan=1048562, inf=14

dkv_pre_atomic: finite=2097152/4194304, nan=2097152, inf=0
dkv_atomic_fp32: finite=0/81920, nan=81920, inf=0
dkv_postprocess_bf16: finite=0/81920, nan=81920, inf=0

autograd_tl_dq: finite=0/1048576, nan=1048562, inf=14
autograd_tl_dkv: finite=0/81920, nan=81920, inf=0
autograd_tl_dsink: 全 finite
```

与 staged debug 的对比：

- staged debug 中，在不执行原始 `atomic_addx4` 写回路径时，`dQ_debug_pre_copy` 和 `dKV_pre_atomic_debug` 全 finite。
- writeback debug 中，加入原始 `split_store + atomic_addx4` 后，`dq_direct_fp32` 已经变成 NaN/Inf，`dkv_pre_atomic` 也有一半 NaN，最终 `dkv_atomic_fp32` 全 NaN。

当前最强指向：

1. `P/dP/GEMM` 数学路径本身不是 NaN 首发点。
2. `postprocess` 不是首发点，因为 `dkv_atomic_fp32` 在 postprocess 前已经全 NaN。
3. dQ 的 `dQ_shared` 中转不是唯一原因，因为 `dq_direct_fp32` 绕过 shared copy 后仍 NaN。
4. 加入原始 `split_store + atomic_addx4` 写回路径后，原本 finite 的 pre-copy/pre-atomic 结果变为 NaN，说明最可疑点集中在 `atomic_addx4` 写回路径或该路径触发的 TileLang codegen/pass 副作用。

下一步最小化建议：

- 保留同样 kernel，但完全注释/跳过 `atomic_addx4`，确认 dq_direct 是否恢复 finite。
- 将 `atomic_addx4` 替换为标量 `T.atomic_add`，确认是否仅 addx4 触发。
- 将 `atomic_addx4` 写入目标改成 `[B, S, topk, D]` 的无冲突 debug buffer，确认是否原始 dKV 地址/重复 atomic 引发。
- 关闭 `TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE`，确认是否 pass 与 atomic/shared merge 组合触发。

## 最终根因定位矩阵

运行命令模式：

```bash
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} $PYTHON_BIN tests/deepseekv4/debug_tilelang_sparse_mla_writeback.py --case valid_h16_do_ones --mode <mode>
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} $PYTHON_BIN tests/deepseekv4/debug_tilelang_sparse_mla_writeback.py --case valid_h16_do_ones --mode atomic_addx4 --no-merge
```

证据矩阵：

| mode | merge pass | dq_direct | dkv_atomic/postprocess | 结论 |
| --- | --- | --- | --- | --- |
| skip_atomic | on | finite | dkv 为 0/finite | 不执行 atomic 时无 NaN |
| atomic_dense_debug | on | NaN/Inf | dense debug buffer 半数 NaN | 只要执行 atomic_addx4，即使写无冲突 dense buffer，也污染同 kernel |
| scalar_atomic | on | NaN/Inf | dkv 全 NaN | scalar atomic 也触发，说明不只是 atomic_addx4 向量形式 |
| atomic_addx4 | on | NaN/Inf | dkv 全 NaN | 复现原始 NaN |
| atomic_addx4 | off | finite | dkv/postprocess 全 finite | 关闭 aggressive shared memory merge 后恢复 |

关键结果摘录：

```text
skip_atomic + merge:
  dq_direct_fp32 finite_all=True
  dq_via_shared_bf16 finite_all=True
  dkv_postprocess_bf16 finite_all=True, all zero

atomic_dense_debug + merge:
  dq_direct_fp32 finite_all=False, nan=1048562, inf=14
  dkv_dense_atomic finite_all=False, nan=2097152

scalar_atomic + merge:
  dq_direct_fp32 finite_all=False, nan=1048562, inf=14
  dkv_atomic_fp32 finite_all=False, nan=81920

atomic_addx4 + merge:
  dq_direct_fp32 finite_all=False, nan=1048562, inf=14
  dkv_atomic_fp32 finite_all=False, nan=81920

atomic_addx4 + no_merge:
  dq_direct_fp32 finite_all=True
  dq_via_shared_bf16 finite_all=True
  dkv_atomic_fp32 finite_all=True
  dkv_postprocess_bf16 finite_all=True
```

最终根因判断：

```text
根因类别：TileLang aggressive shared memory merge pass 与 backward kernel 中 atomic 写回路径组合触发的 codegen/pass 问题。
```

理由：

1. skip atomic + merge 恢复 finite，说明 NaN 需要 atomic 写回路径参与。
2. dense atomic + merge 仍 NaN，说明不是原始 `dKV[Indices]` scatter 地址或重复 atomic 唯一导致。
3. scalar atomic + merge 仍 NaN，说明不是 `atomic_addx4` 向量 primitive 独有。
4. atomic_addx4 + no_merge 全部 finite，说明关闭 `TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE` 即可规避。
5. NaN 会污染同 kernel 内的 `dq_direct_fp32`，即使它绕过 dQ shared copy，说明是 pass/codegen 级副作用，不是 postprocess 或 bf16 copy 首发。

最小触发条件：

```text
valid_h16_do_ones
B=1, S=128, H=16, D=512, S_kv=160, topk=64
需要 atomic 写回路径
需要启用 TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE
不需要 -1 invalid index
不需要 H H<16 padded head
```

建议修复：

1. 对 DSv4 sparse MLA backward kernel 去掉 `TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE`。
2. 保留后续 correctness 修复：`Indices == -1` 仍需 guard，避免 partial invalid 污染 `dKV[-1]`。
3. 向 TileLang 侧提交最小 reproducer：包含 `atomic + shared memory merge` 导致同 kernel 其它输出 NaN 的证据。

## TileLang 维护者最小 reproducer

面向 TileLang 维护者的单文件最小 reproducer：

```text
tests/deepseekv4/tilelang_shared_merge_atomic_min_repro.py
```

运行命令：

```bash
cd <miles-repo-root>
PYTHON_BIN=${PYTHON_BIN:-python}
SITE_PACKAGES=$($PYTHON_BIN -c "import site; print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SITE_PACKAGES/nvidia/nvshmem/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} $PYTHON_BIN tests/deepseekv4/tilelang_shared_merge_atomic_min_repro.py
```

该脚本固定：

```text
B=1, S=128, H=16, D=512, S_kv=160, topk=64
```

脚本先调用 TileLang sparse MLA forward 得到 `tl_o/lse`，再在 Python 侧计算 `Delta=sum(tl_o*dO)`，随后运行三个 A/B case：

```text
merge + skip_atomic
merge + atomic_addx4
no_merge + atomic_addx4
```

已验证输出摘要：

```text
merge + skip_atomic dKV pre-atomic finite: True
merge + atomic_addx4 dKV atomic finite: False
no_merge + atomic_addx4 dKV atomic finite: True
CONCLUSION: reproduced. NaN/Inf appears only when aggressive shared memory merge is enabled together with atomic_addx4 writeback.
```

实现细节上，`merge` 与 `no_merge` kernel 的计算逻辑相同，唯一差异是是否设置：

```python
tilelang.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE: True
```

