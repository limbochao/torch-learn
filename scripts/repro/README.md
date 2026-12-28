# repro

本目录存放最小复现脚本。

建议脚本文件名包含问题关键词，例如：

- `inductor_dynamic_shape_guard.py`
- `dynamo_graph_break_case.py`

每个脚本尽量在文件头部说明复现目标、依赖环境和运行命令。

已归档脚本：

- [dynamic_shape_symbolic_cases_review/](dynamic_shape_symbolic_cases_review/README.md)：动态 shape 符号重构版 11 类完整 37 条失败复现集、最新 `torch_npu 2.13` 清缓存复测说明，以及旧版 `test_ds_*` 测试源码归档。
- [hstu_layernorm_backward/](hstu_layernorm_backward/README.md)：MT HSTU LayerNorm backward 在 `torch_npu v2.10.0`（A5）上的最小化复现、整改后单块 HSTU 复现，以及两阶段外归约微基准（评估 split-reduction 收益上限）。
- 保留原输入布局，对照 eager 和两份 Welford codegen 的 profiler device 耗时。
  [welford_periodic_load_a5/](welford_periodic_load_a5/README.md)
- [layernorm_mask_bisheng/](layernorm_mask_bisheng/README.md)：LayerNorm eager 与 `torch.compile` 精度对比、固定分块的 mask 重放和 Bisheng UB 错地址校验。
- [cicd/dinov2_cuda_20261027/](cicd/dinov2_cuda_20261027/README.md)：DINOv2 CUDA 训练精度对照，复用 NPU 基线 runner，提供 5/50 轮 benchmark 与 FP32 逐轮误差收集；[下载测试包](cicd/dinov2_cuda_20261027.tar.gz)。尚未在 CUDA 上实测。
- [cicd/dinov2_simt_reduction_20261026/](cicd/dinov2_simt_reduction_20261026/README.md)：DINOv2 最终 LayerNorm 参数梯度的原始完整 kernel、简化归约和固定配置对照；原 32×64 SIMT 配置漏算贡献。

- [cicd/load_order_fixed_20261023/](cicd/load_order_fixed_20261023/README.md)：04 load 重排的固定 tiling
  DSL 对照，复制单个 `run.py` 即可比较集中 load 和就近 load 的 UB 编译结果，打印明确的 tiling，
  可选直接启动并检查 eager 数值。
- `max_pool2d_kernel_1_eager_repro.py`：从用户提供的 `_relu_1` kernel 抽取单个 MaxPool2d eager 子图，
  固定 seed 构造原始 `[16,64,112,112]` 连续 NCHW 输入，默认在 NPU 执行 Inductor 编译和 eager 对比。
- `permute_clone_sum_backward_repro.py`：还原 `[200,192,256]` 反向图中
  `reshape -> permute -> clone -> reshape -> sum(dim=0)` 的原始 eager forward，默认在 NPU 执行
  Inductor 前向与反向编译，并对比 forward、`grad_flat` 和 `grad_bias`。
- `mt_non_layernorm_hotspots_repro.py`：复现 MT 中 `279936` 元素 BF16→FP32 Cast
  和稀疏 ID Unique/IndexAdd，对 cast 比较 Eager 与 Inductor，对原生稀疏算子记录端到端设备耗时。
  稀疏默认 shape 缩小，可传 `--sparse-rows 15808200 --sparse-vocab 193359` 贴近 MT。
  分析和测量边界见 [MT 非 LayerNorm 热点记录](../../docs/issue-logs/codegen/mt/mt-non-layernorm-hotspots.md)。
  转置 clone + sum 与 HSTU projection/SiLU 融合分别由上面的独立子图用例和
  `hstu_layernorm_backward/` 单块 HSTU 用例覆盖。
- `emb_opt_bs400/`：embedding 模型 `bs=400` 的 NPU 动态 shape/group 与静态编译复现，详细用法见子目录 README。
- `simt_template_fused_reduction_precision_repro.py`：融合 add、ReLU、exp、cos 和 sum 的 SIMT template reduction 精度问题复现。
- `rms_norm_simd_multi_reduction_repro.py`：RMSNorm weight grad 的 SIMD 多 reduction 轴 codegen 复现脚本，默认使用原始大 shape。
- `rms_norm_simd_multi_reduction_pass_case.py`：同一表达式的可通过 case，默认使用 `BATCH=2 SEQ=128 HEADS=8 HEAD_DIM=128 CHECK=1`。
- `rms_norm_simd_multi_reduction_manual_tiling.py`：同一表达式的手动 tiling case，默认使用 `R2BLOCK_SUB=7`，覆盖非整除 reduction tile。
- `embedding_backward_cross_device.py`：从 NPU AOT graph 原样还原输入 shape 和 `eager_forward` 算子顺序的标准 PyTorch 片段，支持 CUDA/NPU 的 eager 与 Inductor 性能对比，不依赖 Triton。
- `dlrm_embedding_select_perf.py`：从 DLRM 整网还原一个 `[128,16]` `select + embedding` ATen 片段，支持 CUDA/NPU 的 eager 与 Inductor 对比，不依赖 Triton。
- `dlrm_embedding_dense_backward_perf.py`：复现 DLRM `add + slice + embedding_dense_backward`，拆分报告完整 eager、split eager 和 Inductor split。
- `dlrm_embedding_dense_phases_cross_device.py`：从 0914 DLRM graph 抽取真实 `full` 和融合 atomic scatter
  phase，分别对比 CUDA/NPU 的 Eager 与 Inductor，不依赖 Triton 源码。
- `dlrm_embedding_dense_full_26_cross_device.py`：从 0914 DLRM graph 抽取 26 个真实 full kernel 的
  `[rows, 16]` ATen `full` case，支持按单个 kernel 或全部 26 个 case 对比 CUDA/NPU Eager 与 Inductor。
- `symbolic_mask_perf/`：对比无 `x2` mask、`x2 < 200` 和显式 full-shape 恒真 mask 的三份 SIMT kernel。
- `yolov3_maxpool_channels_last_repro.py`：从 YOLOv3 缓存提取的单个 `max_pool2d`，使用 `torch.compile`
  复现 NPU channels-last 输出 stride 断言失败；默认保留原始 `[8,512,12,16]` 输入。
- `resnet50_batchnorm_channels_last_repro.py`：从 resnet50 训练缓存提取的单个 `batch_norm`，使用
  `torch.compile` 复现 channels-last 输出 stride 断言失败；保留 TorchBench 移除 BN decomposition 的配置，
  默认输入 `[32,64,112,112]`，可用 `SHAPE=1,2,3,3` 缩小输入。
- `tf_efficientnet_b0_pad_channels_last_repro.py`：从 tf_efficientnet_b0 推理缓存提取的单个 `F.pad`，
  使用 `torch.compile` 复现 `constant_pad_nd` 的 channels-last 输出 stride 断言失败；默认输入
  `[128,96,112,112]`，可用 `SHAPE=1,2,3,3` 缩小输入，无需修改 decomposition 或 fallback 配置。
