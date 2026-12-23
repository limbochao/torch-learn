---
title: dtype_optimal_pass 静默降级 to(int64) 导致 fbgemm.bounds_check_indices 类型不匹配
---

# `dtype_optimal_pass` 静默降级 `to(int64)` 导致 `fbgemm.bounds_check_indices` 类型不匹配

## 1. 问题背景

在 Ascend NPU 上使用 `torch_npu` Inductor 运行 TorchEasyRec (`tzrec.eval`, DAT 模型，`with torch.no_grad():`) 时，推理在 `fbgemm_gpu` 的 `SplitTableBatchedEmbeddingBagsCodegen.prepare_inputs` 处报错：

```text
File ".../fbgemm_gpu/split_table_batched_embeddings_ops_training.py", line 4220, in torch_dynamo_resume_in_prepare_inputs_at_4175
    torch.ops.fbgemm.bounds_check_indices(
RuntimeError: offsets dtype must match indices dtype.
```

用户侧观察到的异常现象：

- 在 `fbgemm_gpu 1.5.0` 上 `fbgemm.bounds_check_indices` 的输入 `(indices, offsets)` 都是 `torch.int64`；
- 升级后在 `torch_npu` Inductor 推理路径中，进入 `prepare_inputs` 时 `indices` 为 `int64`、`offsets` 为 `int32`，虽然 `prepare_inputs` 中的 `offsets = offsets.to(dtype=indices.dtype)` 已经执行，但执行完紧接着打印 `offsets.dtype` 仍然是 `torch.int32`，仿佛 `.to(dtype=torch.int64)` 没有生效。

## 2. 复现信息

### 2.1 验证环境

- 机器：`NPU_A5` Docker（Ascend A5 / Ascend950PR），物理卡 2（`ASCEND_RT_VISIBLE_DEVICES=2`）
- conda 环境：`pta_213_cicd`（未做任何环境修改）
- 软件版本：`torch 2.13.0+cpu`、`torch_npu 2.13.0.dev20261111`、`triton 3.6.0`

### 2.2 最小复现脚本

无需安装 `fbgemm_gpu` 或 `TorchEasyRec`，仅用 `torch.compile(backend="inductor")` 编译单行 `offsets = offsets.to(dtype=indices.dtype)` 即可稳定复现：

```python
import torch
import torch_npu

torch.npu.set_device(0)


def fn(indices, offsets):
    offsets = offsets.to(dtype=indices.dtype)
    return indices, offsets


indices = torch.tensor([1, 2, 3], dtype=torch.int64, device="npu")
offsets = torch.tensor([0, 1, 3], dtype=torch.int32, device="npu")

for backend in ["eager", "aot_eager", "inductor"]:
    torch._dynamo.reset()
    compiled = torch.compile(fn, backend=backend)
    with torch.no_grad():
        out_indices, out_offsets = compiled(indices, offsets)
    print(f"backend={backend}: indices={out_indices.dtype}, offsets={out_offsets.dtype}")
```

关键日志开关：`TORCH_LOGS="graph_code,aot_graphs,output_code"`。

## 3. 证据链

### 3.1 排除上游 FBGEMM 版本差异

对比 `pytorch/FBGEMM` `v1.5.0` 与 `v1.8.0`：

- `fbgemm_gpu/fbgemm_gpu/split_table_batched_embeddings_ops_training.py` 中的 `prepare_inputs`（`offsets = offsets.to(dtype=indices.dtype)`）无逻辑变更；
- `fbgemm_gpu/fbgemm_gpu/sparse_ops.py` 中的 `bounds_check_indices_abstract` 无变更；
- `fbgemm_gpu/codegen/utils/embedding_bounds_check_host_cpu.cpp` 中的 `fbgemm::bounds_check_indices` schema 无变更。

### 3.2 原始整网日志定位到单子图

在 `tzrec.eval` 日志中，`prepare_inputs` 插桩打印显示：

1. `if force_cast_input_types:` 内部执行 `offsets = offsets.to(dtype=indices.dtype)` 之前：`indices=torch.int64`、`offsets=torch.int32`；
2. 该语句被 Dynamo 切分成独立子图 `model__13_inference_13` 交给 Inductor 编译执行；
3. 子图返回后立刻打印：`indices=torch.int64`、`offsets=torch.int32`；
4. 紧接着 `torch.ops.fbgemm.bounds_check_indices` 因 pybind11 扩展触发 Dynamo graph break 回落 eager 执行，报 `RuntimeError: offsets dtype must match indices dtype.`。

### 3.3 最小复现的后端对照与图变换证据

在 `NPU_A5`（`pta_213_cicd`）运行最小复现脚本结果：

| 配置 | 输出 `indices.dtype` | 输出 `offsets.dtype` | 结论 |
| --- | --- | --- | --- |
| `backend="eager"` | `torch.int64` | `torch.int64` | 正常 |
| `backend="aot_eager"` | `torch.int64` | `torch.int64` | 正常 |
| `backend="inductor"`（默认） | `torch.int64` | `torch.int32` | 复现：类型转换被吞掉 |
| `backend="inductor"` + `SHUT_DOWN_FX_PASS_LIST=dtype_optimal_pass` | `torch.int64` | `torch.int64` | 恢复正常 |

打开 `TORCH_LOGS="graph_code,aot_graphs,output_code"` 后，可见转换是在 **Dynamo 之后、AOTAutograd 之前**（即 Inductor `pre_grad_custom_pass` 阶段）消失的：

- **Dynamo `graph_code`**：

```python
def forward(self, L_offsets_: "i32[3][1]npu:0"):
    l_offsets_ = L_offsets_
    offsets: "i64[3][1]npu:0" = l_offsets_.to(dtype = torch.int64);  l_offsets_ = None
    return (offsets,)
```

- **AOTAutograd `Forward graph 0`**：

```python
def forward(self, arg0_1: "i32[3][1]npu:0"):
    return (arg0_1,)
```

同时 `fw_metadata` 显示 `OutputAliasInfo(output_type=<OutputType.is_input: 3>, base_idx=0)`：AOTAutograd 拿到的已经是 `int32.to(dtype=torch.int32)`，将其折叠为 no-op 直接返回原输入 `arg0_1`。

### 3.4 根因代码与提交溯源

推理模式下（`is_inference_check() == True`），`torch_npu._inductor` 通过 `AscendCustomPrePass` 运行了 `dtype_optimal_pass`：

- 源码位置（`Ascend/pytorch` `master`）：`torch_npu/_inductor/fx_passes/ascend_custom_passes/ascend_graph_pass.py:1235`（`pta_213_cicd` 中位于第 979 行）
- 原始提交：`v2.7.1` 分支 `7ccafe6a64`（2026-01-26，`dezheng889 <xudezheng1@huawei.com>`，`dtype optimal pass upload`）；2026-07-20 随 `72ddcb1b5b`（`pangjiayi`）迁入 `master`；2026-10-23 由 `e3e32ca2cc`（`luqichao`）补充了非 Tensor metadata 判空保护。

核心问题代码（`ascend_graph_pass.py:1238, 1279-1305`）：

```python
cast_dtype_limit = [torch.float32, torch.int32, torch.bool, torch.int16, torch.int8]
...
if node.op == "call_method":
    input_node = node.args[0]
    input_fake = (
        input_node.meta.get("example_value", None)
        if hasattr(input_node, "meta")
        else None
    )
    input_dtype = (
        input_fake.dtype if isinstance(input_fake, torch.Tensor) else None
    )
    target_dtype = (
        node.args[1] if len(node.args) > 1 else node.kwargs.get("dtype", None)
    )
    if (
        input_dtype in cast_dtype_limit
        and node.target == "to"
        and target_dtype == torch.int64
    ):
        if len(node.args) > 1:
            node.args = (node.args[0], torch.int32)  # update the positional dtype
        else:
            node.kwargs = {
                **node.kwargs,
                "dtype": torch.int32,
            }  # update the kwargs dtype
        changed = True
```

### 3.5 与上游 PyTorch / GPU Inductor 的设计差异

上游 PyTorch / GPU Inductor **不存在** `dtype_optimal_pass` 这类在 `pre_grad` FX 图层直接篡改显式 `.to(torch.int64)` 的 pass。

上游 GPU 的同类优化是 `indexing_dtype_strength_reduction`（`torch/_inductor/optimize_indexing.py:99`，在 `torch/_inductor/codegen/simd.py:3180` 调用）：

- **阶段不同**：工作在 Scheduler / Triton codegen 的单个 kernel `LoopBody` 内部，只缩小内部中间计算精度，绝不改变外部可见张量或子图输出的 dtype；
- **安全性不同**：基于 Value Range Analysis 检查被支配的所有下游节点与 indirect indexing 表达式值域，确认完全可由 `int32` 无损表示才降精度，且写回 `int64` buffer 时仍保持 `int64`。

## 4. `dtype_optimal_pass` 存在的问题清单

1. **无条件改写图输出 dtype，破坏子图边界契约（本次故障直接原因）**：未排除 `output` 节点的输入（及视图/别名链）。当 `.to(torch.int64)` 位于 graph break 前（如 `fbgemm.bounds_check_indices` 之前），子图返回给 eager 的张量 dtype 被静默改为 `int32`，导致下游强类型算子报错。
2. **缺少下游算子类型兼容性与溢出分析**：未检查消费该节点的下游算子是否要求 `int64` 或参数 dtype 一致，也未验证 `arange(..., dtype=torch.int64)` / `.to(torch.int64)` 之后的 `cumsum`、乘法、归约等计算在 `int32` 下是否溢出。
3. **`float32 -> int64` 降级为 `int32` 存在静默溢出**：`cast_dtype_limit` 包含 `torch.float32`，但 `float32` 数值范围远超 `int32`，不做值域证明直接改写为 `to(torch.int32)` 会造成静默截断。
4. **位置参数改写截断额外参数**：`node.args = (node.args[0], torch.int32)` 丢弃了 `node.args[2:]`（如 `non_blocking`、`copy` 参数）。
5. **未同步更新 `node.meta["example_value"]`**：改写 `arange` / `to` 的 dtype 后未刷新节点的 fake tensor metadata，后续 `pre_grad` pass 读到的 `example_value.dtype` 仍为 `torch.int64`，与实际图不一致。

## 5. 结论、绕过与修复建议

### 5.1 临时绕过

在运行脚本中通过 `torch_npu` 已提供的环境变量关闭该 pass（定义见 `torch_npu/_inductor/fx_passes/ascend_custom_passes/register_custom_pass.py:31`）：

```bash
export SHUT_DOWN_FX_PASS_LIST=dtype_optimal_pass
```

已在 `NPU_A5` 的 `pta_213_cicd` 上验证，开启该环境变量后 `offsets.to(dtype=indices.dtype)` 正确返回 `torch.int64`。

### 5.2 修复方向

- **短期止血**：在 `dtype_optimal_pass` 中禁止改写 `output` 节点输入及存在未验证下游算子的节点；将 `torch.float32` 从 `cast_dtype_limit` 中移除；位置参数改写保留 `node.args[2:]` 并同步刷新 `example_value`；或将其移入 `DEFAULT_SHUT_DOWN_PASSES` 默认关闭。
- **长期根治**：对齐上游 GPU 的 `indexing_dtype_strength_reduction`，将 `int64 -> int32` 降精度收敛到 codegen / `LoopBody` 内部并基于值域分析保证等价性，不在 `pre_grad` FX 图层直接篡改显式 `.to(torch.int64)` 的输出类型。
