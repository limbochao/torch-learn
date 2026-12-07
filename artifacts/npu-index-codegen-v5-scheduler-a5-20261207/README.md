# Index codegen v5、!51001 和 !51049 的 NPU_A5 对比

## 结果

| 用例 | 每方案完整 step | Index codegen v5 | !51001 统一轴 | !51049 no-linear fallback |
| --- | ---: | ---: | ---: | ---: |
| FP16 `mean + cat` 前向 | 90 | **12.7375 µs**（2） | 26.5253 µs（3） | 46.5227 µs（4） |
| FP32 DenseNet 前向 + 反向 | 12 | **1549.1117 µs**（120） | 1827.5141 µs（120） | 1800.0493 µs（120） |

括号内为每步 kernel 数。用 profiler 的 HostToDevice 事件对齐 step，逐步累加原始
`kernel_details.csv` 的 `Duration(us)`，再取均值。只统计 kernel 的设备执行时间，
排除 launch 间隔、预热和编译。Mean + cat 每段取中间 30 步，共 3 段；DenseNet 取一段的中间 12 步。
[结果汇总 CSV](summary.csv)

三个方案的 Mean + cat 输出均逐元素一致，DenseNet 的 56 个张量均通过 `atol=rtol=1e-3`。
DenseNet 相对于 eager 的最大绝对误差在 Index codegen v5 上为 `0.0003662109375`，
在两个 PR 上均为 `0.00018310546875`。

## 源码和运行环境

2026-12-07 在 NPU_A5 Docker 容器的 `pta_213_case` 环境运行。Python 为 3.11.15，PyTorch 为 `2.13.0+cpu`，
torch-npu 为 `2.13.0.dev20261129`，Triton 为 `3.6.0`，CANN 为 `9.3.0-beta.1`。
各方案在独立进程中加载对应的 `torch_npu._inductor` Python 源码，设备运行时沿用已安装库。

| 方案 | 实测源码 | Mean + cat 物理卡 | DenseNet 物理卡 |
| --- | --- | ---: | ---: |
| Index codegen v5 | `codex/index-codegen-v5-rebase-v2` 的 `5685e9baf3`，已包含 `cad4b8e11f9` 的 scheduler 改动 | 7 | 7 |
| !51001 | `3835da23f1`，统一轴后保留融合 | 7 | 3 |
| !51049 | 在 `78f17607ac` 上引入 `dd453df4ec` 的 split 轴移除保护，复用基线的 no-linear fallback | 7 | 2 |

Index codegen v5 的 `scheduler.py` 和 `cad4b8e11f9` 中的版本逐字节一致，融合重检调用
`self.can_fuse(node1, node2, is_reorder_round)`。全部设备为 Ascend950PR，进程内为 `npu:0`。
Index codegen v5 选卡时卡上无进程，随后启动 DenseNet 时卡上有 1 个其他进程，快照利用率为 0%。
两个 PR 沿用原对比的实际采样，三组 DenseNet 数值对应表中的不同物理卡。
[Index codegen v5](https://gitcode.com/HinPeng/pytorch/commit/5685e9baf3acf9b1c163cec44556bf610d2f41c7?ref=codex/index-codegen-v5-rebase-v2) · [Scheduler 变更](https://gitcode.com/Ascend/pytorch/commit/cad4b8e11f9b6476c8355436c355a3229011052b?ref=master) · [!51001](https://gitcode.com/Ascend/pytorch/pull/51001/diffs) · [!51049](https://gitcode.com/Ascend/pytorch/pull/51049/diffs) · [原性能对比](../../docs/issue-logs/codegen/npu-unified-axis-fix-performance.md)

两个用例均为静态形状。Mean + cat 使用三份 FP16 输入，形状分别为
`(199, 10, 6, 64)`、`(199, 10, 10, 64)` 和 `(199, 640)`，启用 ComboKernel、
子 kernel 独立分块和 `max_autotune`。DenseNet 使用 `Fragment(1).eval()`，
输入形状为 `(128, 144, 16, 16)`，反向入口为 `out.sum().backward()`。
[DenseNet 原用例](https://gitcode.com/jimmycao9929/inductor-feature-cases/blob/67547e27be91e345e90732cfa170eb8c9ba41109/phlippe_densenet_static_train/repro_model_y4.py)

## 完整 DSL 和 IR

| 方案 | 图 | 生成代码 | 融合前 IR | 融合后 IR |
| --- | --- | --- | --- | --- |
| Index codegen v5 | Mean + cat | [output_code.py](mean-cat/graphs/model__0_inference_0.0/output_code.py) | [ir_pre_fusion.txt](mean-cat/graphs/model__0_inference_0.0/ir_pre_fusion.txt) | [ir_post_fusion.txt](mean-cat/graphs/model__0_inference_0.0/ir_post_fusion.txt) |
| Index codegen v5 | DenseNet 前向 | [output_code.py](densenet/graphs/model__0_forward_1.0/output_code.py) | [ir_pre_fusion.txt](densenet/graphs/model__0_forward_1.0/ir_pre_fusion.txt) | [ir_post_fusion.txt](densenet/graphs/model__0_forward_1.0/ir_post_fusion.txt) |
| Index codegen v5 | DenseNet 反向 | [output_code.py](densenet/graphs/model__0_backward_3.1/output_code.py) | [ir_pre_fusion.txt](densenet/graphs/model__0_backward_3.1/ir_pre_fusion.txt) | [ir_post_fusion.txt](densenet/graphs/model__0_backward_3.1/ir_post_fusion.txt) |
| !51001 | Mean + cat | [output_code.py](pr51001/mean-cat/graphs/model__0_inference_0.0/output_code.py) | [ir_pre_fusion.txt](pr51001/mean-cat/graphs/model__0_inference_0.0/ir_pre_fusion.txt) | [ir_post_fusion.txt](pr51001/mean-cat/graphs/model__0_inference_0.0/ir_post_fusion.txt) |
| !51001 | DenseNet 前向 | [output_code.py](pr51001/densenet/graphs/model__0_forward_1.0/output_code.py) | [ir_pre_fusion.txt](pr51001/densenet/graphs/model__0_forward_1.0/ir_pre_fusion.txt) | [ir_post_fusion.txt](pr51001/densenet/graphs/model__0_forward_1.0/ir_post_fusion.txt) |
| !51001 | DenseNet 反向 | [output_code.py](pr51001/densenet/graphs/model__0_backward_3.1/output_code.py) | [ir_pre_fusion.txt](pr51001/densenet/graphs/model__0_backward_3.1/ir_pre_fusion.txt) | [ir_post_fusion.txt](pr51001/densenet/graphs/model__0_backward_3.1/ir_post_fusion.txt) |
| !51049 | Mean + cat | [output_code.py](pr51049/mean-cat/graphs/model__0_inference_0.0/output_code.py) | [ir_pre_fusion.txt](pr51049/mean-cat/graphs/model__0_inference_0.0/ir_pre_fusion.txt) | [ir_post_fusion.txt](pr51049/mean-cat/graphs/model__0_inference_0.0/ir_post_fusion.txt) |
| !51049 | DenseNet 前向 | [output_code.py](pr51049/densenet/graphs/model__0_forward_1.0/output_code.py) | [ir_pre_fusion.txt](pr51049/densenet/graphs/model__0_forward_1.0/ir_pre_fusion.txt) | [ir_post_fusion.txt](pr51049/densenet/graphs/model__0_forward_1.0/ir_post_fusion.txt) |
| !51049 | DenseNet 反向 | [output_code.py](pr51049/densenet/graphs/model__0_backward_3.1/output_code.py) | [ir_pre_fusion.txt](pr51049/densenet/graphs/model__0_backward_3.1/ir_pre_fusion.txt) | [ir_post_fusion.txt](pr51049/densenet/graphs/model__0_backward_3.1/ir_post_fusion.txt) |

Triton 编译产物按 `triton_cache_key` 存在各用例的 `triton-ir/` 目录下。每个实际使用的变体都保存完整的
`.source` 和 `.ttir`，经过适配器阶段的变体同时保存 `.ttadapter`。纯 SIMT 路径直接从 TTIR
生成设备二进制。两组历史运行的 key 由原始生成代码和选中配置复算，并与容器内的编译缓存核对。
完整 DSL、IR、原始 tiling 和 `kernel_details.csv` 均按原始字节保存。[SHA-256 清单](SHA256SUMS)

## Best tiling 和原始 profile

| 方案 | 用例 | 选中配置与 IR 索引 | 原始 `kernel_details.csv` |
| --- | --- | --- | --- |
| Index codegen v5 | Mean + cat | [Tiling 和 IR 索引](mean-cat/selected_tiling.json) | [第 1 段](mean-cat/profile/capture-1/kernel_details.csv) · [第 2 段](mean-cat/profile/capture-2/kernel_details.csv) · [第 3 段](mean-cat/profile/capture-3/kernel_details.csv) |
| Index codegen v5 | DenseNet | [Tiling 和 IR 索引](densenet/selected_tiling.json) | [第 1 段](densenet/profile/capture-1/kernel_details.csv) |
| !51001 | Mean + cat | [Tiling](pr51001/mean-cat/selected_tiling.json) · [IR 索引](pr51001/mean-cat/triton_ir_index.json) | [第 1 段](pr51001/mean-cat/profile/capture-1/kernel_details.csv) · [第 2 段](pr51001/mean-cat/profile/capture-2/kernel_details.csv) · [第 3 段](pr51001/mean-cat/profile/capture-3/kernel_details.csv) |
| !51001 | DenseNet | [Tiling](pr51001/densenet/selected_tiling.json) · [IR 索引](pr51001/densenet/triton_ir_index.json) | [第 1 段](pr51001/densenet/profile/capture-1/kernel_details.csv) |
| !51049 | Mean + cat | [Tiling](pr51049/mean-cat/selected_tiling.json) · [IR 索引](pr51049/mean-cat/triton_ir_index.json) | [第 1 段](pr51049/mean-cat/profile/capture-1/kernel_details.csv) · [第 2 段](pr51049/mean-cat/profile/capture-2/kernel_details.csv) · [第 3 段](pr51049/mean-cat/profile/capture-3/kernel_details.csv) |
| !51049 | DenseNet | [Tiling](pr51049/densenet/selected_tiling.json) · [IR 索引](pr51049/densenet/triton_ir_index.json) | [第 1 段](pr51049/densenet/profile/capture-1/kernel_details.csv) |

`selected_tiling.json` 按实际 Triton launch 顺序保存选中配置和运行时 BLOCK。两个 PR 的 `triton_ir_index.json`
按相同顺序记录编译期配置和 `triton_cache_key`。历史 DenseNet 的 profiler 会截掉部分长 kernel 名的前缀，
重算时用唯一后缀回配完整名称，逐步核对 46 次 Triton launch 和全部 120 条设备记录。
