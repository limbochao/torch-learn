# HSTU LayerNorm Backward 复现与对照脚本

本目录归档 MT 模型 HSTU LayerNorm backward 在 `torch_npu v2.10.0`（Ascend 950PR / A5）上的最小化复现、整改后的单块 HSTU 复现，以及两阶段外归约微基准。

整网耗时和优化目标见 [MT 单步性能总结](../../../docs/issue-logs/codegen/mt/index.md)。
详细定位与代码路径见 [HSTU LayerNorm 反向分析](../../../docs/issue-logs/codegen/mt/hstu-layernorm-backward-v210-analysis.md)。

MT 中 LayerNorm 以外的 Cast 与稀疏索引热点另有独立脚本，支持 Cast 的 Eager/Inductor
对比和原生稀疏算子端到端 profiling：
[`../mt_non_layernorm_hotspots_repro.py`](../mt_non_layernorm_hotspots_repro.py)。

原始 MT trace 的耗时拆解和 A5 全尺寸复现结果见
[MT 非 LayerNorm 热点分析](../../../docs/issue-logs/codegen/mt/mt-non-layernorm-hotspots.md)。

## 文件说明

- `hstu_layernorm_backward_repro.py`：最小化 HSTU LayerNorm backward 复现脚本。
  - `--mode fused_silu_u`：精确还原 MT 反向图 `proj_out [38400, 1024] -> silu -> view -> transpose(1,2).contiguous() -> chunk(4)[3] * layer_norm(attn_out)`，默认不打任何 monkey-patch，直接验证原生 `v2.10.0` codegen、精度及 profiler 硬件计数器（`Block Num`、`aiv_mte2_ratio`、`aiv_vec_ratio`）。
  - `--realize-heavy-reuse`：仅用于对照验证“多用户重算算子（`sigmoid`/`exp` 等）提前 materialize”后的 DSL 坍缩与融合效果（4D 拆分为 2 个 kernel 坍缩为 2D 融合 kernel）。
  - `--mode contiguous_u`：直接使用连续 `[200, 2, 192, 128]` 的 `u`，用于隔离上游转置视图内联的影响。
- `hstu_block_inductor_repro.py`：整改后的单块 HSTU（`--kind self` / `--kind cross`）复现脚本。
  - 默认直接运行原生 autotune，不再默认 monkey-patch `triton_config_npu_index`（避免把 A5 的 MTE2 瓶颈改写为 Vector 瓶颈并掩盖原生精度问题）。
  - 仅在显式传入 `--match-trace-config` 时复现原 trace 固定分块；支持 `--realize-heavy-reuse` 与硬件计数器汇总。
- `two_stage_outer_reduction_bench.py`：独立 Triton 两阶段外归约微基准（`[76800, 128] -> [128]` 双输出 `dweight + dbias`），用于评估沿归约轴切分（split-reduction）的收益上限，仅做评估参考。
- `run_npu_perf.sh`：Ascend NPU 性能测速启动器，自动导出 `INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1` 并通过 `LD_PRELOAD` 加载 `libmspti.so`。

## 运行示例（Ascend NPU）

在 NPU 上进行性能复测时，请统一通过 `run_npu_perf.sh` 启动，并通过 `ASCEND_RT_VISIBLE_DEVICES` 指定空闲卡：

~~~bash
# 1. 最小化 LN backward：原生复现（复现 4D 非融合 ba_1/ba_2 与 4x SiLU 重算）
ASCEND_RT_VISIBLE_DEVICES=0 ./run_npu_perf.sh hstu_layernorm_backward_repro.py \
  --device npu --device-id 0 --mode fused_silu_u \
  --warmup 5 --repeat 10 --profile-dir ./prof_native --dump-code ./debug_native \
  --summary-json ./res_native.json

# 2. 最小化 LN backward：开启重算多用户物化对照（坍缩为 2D 融合 dweight+dbias）
ASCEND_RT_VISIBLE_DEVICES=0 ./run_npu_perf.sh hstu_layernorm_backward_repro.py \
  --device npu --device-id 0 --mode fused_silu_u --realize-heavy-reuse \
  --warmup 5 --repeat 10 --profile-dir ./prof_reuse --dump-code ./debug_reuse \
  --summary-json ./res_reuse.json

# 3. 最小化 LN backward：连续 u 基线对照
ASCEND_RT_VISIBLE_DEVICES=0 ./run_npu_perf.sh hstu_layernorm_backward_repro.py \
  --device npu --device-id 0 --mode contiguous_u \
  --warmup 5 --repeat 10 --profile-dir ./prof_contig --dump-code ./debug_contig \
  --summary-json ./res_contig.json

# 4. 整改后的单块 HSTU（self / cross）原生复现
ASCEND_RT_VISIBLE_DEVICES=0 ./run_npu_perf.sh hstu_block_inductor_repro.py \
  --device npu --device-id 0 --kind self \
  --warmup 3 --repeat 5 --profile-dir ./prof_block_self --summary-json ./res_block_self.json

# 5. 两阶段外归约微基准（评估 split-reduction 收益上限）
ASCEND_RT_VISIBLE_DEVICES=0 ./run_npu_perf.sh two_stage_outer_reduction_bench.py \
  --device-id 0 --splits 14,28,32,48,56,64 --rblock 64 \
  --warmup 10 --repeat 20 --summary-json ./res_two_stage.json
~~~

## 其他设备说明

- `hstu_layernorm_backward_repro.py` 和 `hstu_block_inductor_repro.py` 均支持 `--device cuda` / `--device cpu`（非 NPU 设备不依赖 `run_npu_perf.sh`，可直接 `python <script.py> --device cuda`）。
- 建议每次对照测试使用独立的 `--profile-dir`、`--dump-code` 和 `TORCHINDUCTOR_CACHE_DIR`，避免不同实验配置复用同一缓存。
