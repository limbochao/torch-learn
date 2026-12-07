# Index codegen v5 的 NPU_A5 复测

2026-12-07 在 NPU_A5 Docker 容器的 `pta_213_case` 环境完成。运行时为 Python 3.11.15、
PyTorch `2.13.0+cpu`、torch-npu `2.13.0.dev20261129`、Triton `3.6.0` 和 CANN `9.3.0-beta.1`。
使用 Ascend950PR 物理卡 7，进程内为 `npu:0`。选卡时无进程，利用率为 0%。
DenseNet 启动前卡上已有 1 个其他进程，当时利用率仍为 0%。

两个用例都从 `codex/index-codegen-v5-rebase-v2` 的 `5685e9baf3` 加载
`torch_npu._inductor` Python 源码，设备运行时沿用 `pta_213_case` 的已安装库。
该提交的 `scheduler.py` 和 `cad4b8e11f9` 中的版本逐字节一致，
融合重检已经调用 `self.can_fuse(node1, node2, is_reorder_round)`。
[测试提交](https://gitcode.com/HinPeng/pytorch/commit/5685e9baf3acf9b1c163cec44556bf610d2f41c7?ref=codex/index-codegen-v5-rebase-v2) · [Scheduler 变更](https://gitcode.com/Ascend/pytorch/commit/cad4b8e11f9b6476c8355436c355a3229011052b?ref=master)

## 结果

| 用例 | Eager 对拍 | 完整 step | 每步 kernel 数 | 每步设备耗时均值（µs） |
| --- | --- | ---: | ---: | ---: |
| FP16 `mean + cat` 前向 | 三个输出逐元素一致 | 90 | 2 | 12.7375 |
| FP32 DenseNet 前向 + 反向 | 56 个张量通过，最大绝对误差 0.0003662109375 | 12 | 120 | 1549.1117 |

两个用例均为静态形状。Mean + cat 使用原用例的三个 FP16 输入，形状分别为
`(199, 10, 6, 64)`、`(199, 10, 10, 64)` 和 `(199, 640)`，启用 ComboKernel、
子 kernel 独立分块和 `max_autotune`。DenseNet 使用 `Fragment(1).eval()`，
输入形状为 `(128, 144, 16, 16)`，反向入口为 `out.sum().backward()`。
[DenseNet 原用例](https://gitcode.com/jimmycao9929/inductor-feature-cases/blob/67547e27be91e345e90732cfa170eb8c9ba41109/phlippe_densenet_static_train/repro_model_y4.py)

用 profiler 的 HostToDevice 事件对齐 step，逐步累加原始 `kernel_details.csv` 的 `Duration(us)`，
再取均值。耗时口径为 kernel 在设备上的执行时间，排除了 launch 间隔、预热和编译。
[结果汇总 CSV](summary.csv)

## 完整 DSL 和 IR

| 图 | 生成代码 | 融合前 IR | 融合后 IR |
| --- | --- | --- | --- |
| Mean + cat | [output_code.py](mean-cat/graphs/model__0_inference_0.0/output_code.py) | [ir_pre_fusion.txt](mean-cat/graphs/model__0_inference_0.0/ir_pre_fusion.txt) | [ir_post_fusion.txt](mean-cat/graphs/model__0_inference_0.0/ir_post_fusion.txt) |
| DenseNet 前向 | [output_code.py](densenet/graphs/model__0_forward_1.0/output_code.py) | [ir_pre_fusion.txt](densenet/graphs/model__0_forward_1.0/ir_pre_fusion.txt) | [ir_post_fusion.txt](densenet/graphs/model__0_forward_1.0/ir_post_fusion.txt) |
| DenseNet 反向 | [output_code.py](densenet/graphs/model__0_backward_3.1/output_code.py) | [ir_pre_fusion.txt](densenet/graphs/model__0_backward_3.1/ir_pre_fusion.txt) | [ir_post_fusion.txt](densenet/graphs/model__0_backward_3.1/ir_post_fusion.txt) |

Triton 编译产物按 `triton_cache_key` 存在各用例的 `triton-ir/` 目录下。
每个实际使用的编译变体都有完整的 `.source`、`.ttir` 和 `.ttadapter`。
Mean + cat 的 2 次 Triton launch 对应 2 个变体，DenseNet 的 46 次 Triton launch 对应 36 个变体。
归档文件已与容器内原始产物逐字节校验。[SHA-256 清单](SHA256SUMS)

## Best tiling 和原始 profile

- Mean + cat 的 tiling 按实际 launch 顺序记录，包含选中配置、编译期配置和运行时 BLOCK。
  [Tiling JSON](mean-cat/selected_tiling.json) · [第 1 段 kernel_details.csv](mean-cat/profile/capture-1/kernel_details.csv) · [第 2 段](mean-cat/profile/capture-2/kernel_details.csv) · [第 3 段](mean-cat/profile/capture-3/kernel_details.csv)
- DenseNet 的 tiling 涵盖一次完整前向和反向中的所有 Triton launch。
  [Tiling JSON](densenet/selected_tiling.json) · [kernel_details.csv](densenet/profile/capture-1/kernel_details.csv)
