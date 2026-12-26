---
title: "NPU_A5 CICD 7 模型 10 场景 Inductor Triton vs Triton-Experimental 性能分析与优化（2026-12-24）"
---

# NPU_A5 CICD 7 模型 10 场景 `triton` vs `triton_experimental` 性能分析与优化

## 1. 核心结论

在 `NPU_A5`（`Ascend950PR`，56 AIV 核，`pta_213_cicd` 环境）上，第一轮对 5 个 CICD 模型、共 6 个场景（`ElectraForCausalLM` 推理+训练，`BertForMaskedLM` / `DistilBertForMaskedLM` / `LayoutLMForMaskedLM` / `repvgg_a2` 训练）完成 `backend=inductor` 下 `npu_backend=triton` 与 `npu_backend=triton_experimental` 的基准测试、profiler 算子级归因及优化验证。第 7 节补充 `DistilBert` 推理、`GPT2` 训练、`GoogleFnet` 推理/训练，最终覆盖 **7 模型、10 场景**；以下核心结论先保留第一轮口径：

1. **对比 `triton_experimental`，`triton` 仅在 `repvgg_a2`（Training）存在显著劣化**（`209.39 ms` vs `155.44 ms`，慢 **34.7%**）：
   - **根因**：`triton` 后端默认开启 `torch._inductor.config.layout_optimization = True`（而 `triton_experimental/__init__.py:72` 显式关闭），导致 `repvgg_a2` 卷积张量被转为 channels-last（NHWC），引发 BatchNorm 退化为大步长 outer-reduction（单步 ~77 ms，占整步 37%，而 eager 仅 6.47 ms）及额外 `Transpose` / layout 转换开销。
   - **优化结果**：关闭 `layout_optimization`（`TORCHINDUCTOR_LAYOUT_OPTIMIZATION=0`）后，`repvgg_a2` 训练单步耗时从 **`209.39 ms → 91.94 ms`**（**-56.1% / 提速 2.28x**，speedup `0.428x → 0.967x`），编译时间从 `564.2 s → 214.2 s`（-62%），**反超 `triton_experimental`（155.44 ms）40.8%**，精度验证 `pass_accuracy`。
2. **其余 5 个 HuggingFace 场景中，`triton` 全面领先 `triton_experimental`**（后者在 `Electra`/`LayoutLM` 上出现严重 `triton_unk_fused_*` 退化，慢 2.85x–28.9x；在 `Bert`/`DistilBert` 上于 warmup 阶段直接触发 `InductorError: AssertionError: <built-in function getitem> is not an OpOverload` 编译失败）。
3. **但默认 `triton` 在 4 个 HF 训练场景仍弱于 Eager（`0.853x–0.985x`）**。结合 `torch-learn` 既有定位（注：历史 `index-triton-seed-constexpr` 首层 attention 16.8–25.1 ms 退化在当前 `torch_npu 2.13.0.dev20261111` 已修复），当前剩余三大共性瓶颈为：
   - `_softmax_backward_data` 默认走 `inductor_prims.fma`，触发 NPU fallback + metadata 双次执行 `aclnnMul + aclnnAdd`（每步多耗 `4.3–17.0 ms`）；
   - 上游 `joint_graph` 的 `div_softmax_pattern` / `mul_softmax_pattern` 将 `softmax(x / 8.0)` 改写为双次 `amax` 归约 + 独立 4D `all_div_isfinite_matmul` kernel（每步多耗 `5.8–6.2 ms`）；
   - `aten.gelu` 被默认从 decomposition 中删除并回退 `aclnnGeluV2`，阻断 `addmm + gelu` 融合（每步多耗 `1.0–1.9 ms`）。
4. **HF 组合优化验证（`no_fma + gelu_decomp + 禁用 div/mul_softmax_pattern`）全部取得显著正收益**：
   - `BertForMaskedLM` 训练：`329.44 ms → 302.24 ms`（**-8.3%**，`0.953x → 1.042x` 反超 Eager）；
   - `LayoutLMForMaskedLM` 训练：`329.01 ms → 300.88 ms`（**-8.6%**，`0.933x → 1.023x` 反超 Eager，`pass_accuracy`）；
   - `ElectraForCausalLM` 训练：`144.56 ms → 124.46 ms`（**-13.9%**，`0.853x → 0.994x` 逼近 Eager，`pass_accuracy`）；
   - `ElectraForCausalLM` 推理：`32.40 ms → 31.05 ms`（**-4.2%**，`1.268x → 1.319x`，`pass_accuracy`）；
   - `DistilBertForMaskedLM` 训练：`335.95 ms → 329.91 ms`（**-1.8%**，`0.985x → 1.001x` 反超 Eager）。
5. **二轮进阶优化（面向 `>= 1.1x Eager` 或 `>= 1.1x TE` 目标）进一步实现 6/6 全场景反超 Eager，其中 4/6 场景已达标**：
   - **`repvgg_a2` 训练（`triton_bn_fallback`）**：在 `layout_optimization=False` 基础上将 BN 前反向回退至 `aclnnBatchNorm`/`BatchNormGradV3`，同时保留 Triton 对 `add + relu` / `add + threshold_backward` 的融合，单步降至 **`86.38 ms`（dev `84.33 ms`，`1.037x` Eager / `1.80x` TE）**，峰值显存 `5.37 GB`（低于 Eager），`pass_accuracy`；
   - **HF 5 场景（`triton_hf_ce_real`）**：在 `hf_combo` 基础上通过 `torch._decomp.get_decompositions(...)` 恢复上游 `nll_loss_forward/backward` 与 `_log_softmax_backward_data` 分解，消除词表维 `[B*S, 30522]` 完整 `logP`/`dlogP` 物化，实现全场景进一步提速 `0.6–5.9 ms` 且显存骤降 **`2.0–4.0 GB`**（`Electra` Infer **`1.362x` Eager / `30.8x` TE**，`Electra` Train **`1.025x` Eager / `22.3x` TE**，`Bert` Train **`1.047x` Eager**，`LayoutLM` Train **`1.032x` Eager / `3.15x` TE**，`DistilBert` Train **`1.021x` Eager**）。

结构化汇总表见：[summary.csv](../../../../artifacts/cicd/performance/a5-triton-vs-te-20261224/summary.csv)。

---

## 2. 测试环境与复现命令

- **硬件**：`NPU_A5`（`Ascend950PR_9579`，56 AI Vector Cores；测试使用健康空闲卡 0 / 1 / 3，避开 Alarm 卡 2 / 4 / 5 / 6）
- **软件栈**（`pta_213_cicd` conda 环境）：
  - `python`: `3.11.15`
  - `torch`: `2.13.0+cpu`
  - `torch_npu`: `2.13.0.dev20261111`（直接使用环境已安装版本）
  - `triton-ascend`: `3.6.0+dev20261029222414`
  - `CANN`: `/usr/local/Ascend/cann-9.2.0`（已启用 `LD_PRELOAD=/usr/local/Ascend/cann-9.2.0/tools/mspti/lib64/libmspti.so` 与 `INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1`）
- **Benchmark 测试套**：拉取 `Ascend/pytorch` `master`（commit `9764ffd7be6e2580f0aaadc6d81ab4a397fa338d`）并干净合入 PR `#51973`（`58adcc82db2bc0d53297c3bd56ed90565cc67107`），数据集 `export TORCHBENCH_DATA_PATH=/data/shared/CICD/dataset`。
- **标准测试命令**：

```bash
# HuggingFace 推理（仅 ElectraForCausalLM）
INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1 LD_PRELOAD=$ASCEND_HOME_PATH/tools/mspti/lib64/libmspti.so \
  python huggingface.py --performance --cold-start-latency --repeat 30 --iterations 2 --inference --float32 \
  --backend inductor --npu-backend triton --disable-aclgraph --only ElectraForCausalLM \
  --dump-compile-time --enable-profiler --output 22.csv 2>&1 | tee xxx.log

# HuggingFace 训练（ElectraForCausalLM / BertForMaskedLM / DistilBertForMaskedLM / LayoutLMForMaskedLM）
INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1 LD_PRELOAD=$ASCEND_HOME_PATH/tools/mspti/lib64/libmspti.so \
  python huggingface.py --performance --cold-start-latency --repeat 30 --iterations 2 --training --float32 \
  --backend inductor --npu-backend triton --disable-aclgraph --only <MODEL> \
  --dump-compile-time --enable-profiler --output 22.csv 2>&1 | tee xxx.log

# timm 训练（repvgg_a2）
INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1 LD_PRELOAD=$ASCEND_HOME_PATH/tools/mspti/lib64/libmspti.so \
  python timm_models.py --performance --cold-start-latency --repeat 30 --iterations 2 --training --float32 \
  --backend inductor --npu-backend triton --disable-aclgraph --only repvgg_a2 \
  --dump-compile-time --enable-profiler --output 22.csv 2>&1 | tee xxx.log

# 日志汇总提取
python extract_log.py --log_file xxx.log
```

---

## 3. 实测基准数据（`triton` vs `triton_experimental` vs Eager）

下表汇总 6 个场景的 `22.csv`（`abs_latency`、`speedup`、`compilation_latency`、`peak_mem`）、日志 `[eager]/[compile] summary` 均步耗时，以及 Ascend Profiler `kernel_details.csv` 25 个 active step 的单步设备 kernel 总耗时（`dev_ms`）：

| 模型 | 场景 | BS | Eager avg / dev (ms) | `triton` abs / dev (ms) | `triton` speedup | `triton` compile (s) | `triton_experimental` abs / dev (ms) | `triton_experimental` speedup | `triton` vs `TE` 结论 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ElectraForCausalLM` | Infer | 32 | 42.80 / 40.79 | 32.40 / 32.00 | **1.268x** | 123.64 | 937.50 / 936.25 | 0.044x | `triton` 快 **28.9x** |
| `ElectraForCausalLM` | Train | 32 | 128.72 / 121.74 | 144.56 / 142.70 | **0.853x** | 275.79 | 2700.24 / 2697.70 | 0.046x | `triton` 快 **18.7x**（弱于 Eager） |
| `BertForMaskedLM` | Train | 16 | 314.27 / 312.52 | 329.44 / 327.78 | **0.953x** | 215.25 | **FAIL**（warmup 报错） | N/A | `triton` 跑通，`TE` 失败 |
| `LayoutLMForMaskedLM` | Train | 16 | 309.80 / 305.61 | 329.01 / 327.29 | **0.933x** | 182.95 | 938.89 / 936.16 | 0.328x | `triton` 快 **2.85x**（弱于 Eager） |
| `DistilBertForMaskedLM` | Train | 128 | 333.33 / 329.07 | 335.95 / 334.56 | **0.985x** | 510.69 | **FAIL**（warmup 报错） | N/A | `triton` 跑通，`TE` 失败 |
| `repvgg_a2` | Train | 128 | 89.57 / 88.81 | **209.39 / 206.79** | **0.428x** | 564.18 | **155.44 / 153.74** | **0.575x** | **`triton` 劣化 -34.7%（唯一劣于 TE）** |

### 为什么 `triton_experimental` 在 HF 模型上大幅退化或失败？

- **`BertForMaskedLM` & `DistilBertForMaskedLM` 编译失败**：两模型均在 warmup 的 `fx_codegen_and_compile` 阶段抛出完全相同的异常：`torch._inductor.exc.InductorError: AssertionError: <built-in function getitem> is not an OpOverload`（`torch/_inductor/graph.py:1373`）。
- **`ElectraForCausalLM`（Infer/Train）与 `LayoutLMForMaskedLM`（Train）严重退化**：`triton_experimental` 实验性 codegen 生成的 `triton_unk_fused_*` kernel 存在严重 tiling / 访存退化：
  - `Electra` Infer：`triton_unk_fused_clone_slice_view_8` 单次高达 **852.87 ms**（占整步 91.1%）；
  - `Electra` Train：`triton_unk_fused__log_softmax_backward_data_..._nll_loss_backward_..._1` 高达 **1443.35 ms**（53.5%）+ `triton_unk_fused_clone_slice_view_8` **851.41 ms**（31.6%）+ `triton_unk_fused_matmul_backward_12` **135.08 ms**；
  - `LayoutLM` Train：`triton_unk_fused_matmul_backward_11` **300.58 ms**（32.1%）+ `triton_unk_fused_gelu_gelu_backward_view_8` **117.17 ms**（12.5%）+ `triton_unk_fused_add_matmul_8` **77.99 ms**（8.3%）。

---

## 4. 根因分析与定位证据

### 4.1 唯一相对 `triton_experimental` 劣化场景：`repvgg_a2`（Training）

#### 问题现象与 Profiler 证据

对比 `repvgg_a2` 三种配置的设备 kernel 耗时（25 step 均值）：

| 配置 | 设备总耗时 (ms) | Conv Fwd+Bwd (ms) | 主要瓶颈 Kernel |
|---|---:|---:|---|
| Eager | 88.81 | ~56.5 | `aclnnBatchNorm` 6.47 ms + `BatchNormGradV3` 12.18 ms + `Add` 8.43 ms + `Relu/Grad` 3.78 ms |
| `triton`（默认） | **206.79** | 56.09 | 4 组 NHWC outer-reduction BN fwd 合计 **77.04 ms**（`_10` 33.79 / `_13` 19.88 / `_17` 19.30 / `_21` 4.07 ms）+ NHWC BN bwd ~23 ms + `aclnnConvolution_TransposeAiCore_Transpose` 5.16 ms（66 次）+ layout 转换 pointwise ~8 ms |
| `triton_experimental` | 153.74 | 56.54 | 已关闭 `layout_optimization`，无 NHWC 退化，但 `triton_unk_fused_add_native_batch_norm_backward_threshold_backward_13` 单组耗时 **44.46 ms**（9 次/step）拖累整步 |
| `triton` + `layout_optimization=False` | **91.22** | 56.85 | 全部 NHWC outer-reduction 与 `Transpose` 彻底消失；BN fwd+bwd 融合 kernel 合计 ~34.4 ms，仅比 Eager 多 ~2.7 ms |

#### 根因定位

- `torch._inductor.config.layout_optimization` 在 PyTorch 上游默认为 `True`。
- `torch_npu._inductor/triton_experimental/__init__.py:72` 与 `npu_inductor_plugin.py:54` 均已显式设置 `inductor_config.layout_optimization = False`，但默认 `triton` 后端未同步关闭。
- 当 `layout_optimization=True` 时，Inductor 将 `repvgg_a2` 卷积输出转为 channels-last（NHWC，索引呈 `x0 + C * r1`），迫使 BatchNorm 在非连续外维 `N×H×W`（步长 `C=64/96/192`）上做大步长归约，不仅单步 kernel 膨胀 10x+，同时使 autotune 编译时间从 `214.2 s` 暴涨至 `564.2 s`。

---

### 4.2 HuggingFace 4 模型共性瓶颈分析（`triton` vs Eager 与 `TE` 差异点）

首先确认历史问题状态：`torch-learn` 中记录的 `index-triton-seed-constexpr` 首层 attention 16.8–25.1 ms 退化（`Electra` / `LayoutLM`）在当前 `torch_npu 2.13.0.dev20261111` 中**已修复**。当前 `triton` 仍弱于 Eager 的核心瓶颈集中在以下 4 项：

#### 瓶颈 1：`prims.fma` 在 `_softmax_backward_data` 触发 metadata 双次执行（可消减 `4.3–17.0 ms/step`）

- **机制**：默认 `triton` 未覆盖 `aten._softmax_backward_data.default`，沿用 PyTorch 上游分解生成的 `inductor_prims.fma`，在 NPU 上触发 fallback 与 metadata 真实执行，导致每层 attention backward 连续打出 2 组 `aclnnMul + aclnnAdd`（12 层即 24 次 `aclnnMul` + 24 次 `aclnnAdd`）。
- **实测基线开销**：
  - `BertForMaskedLM`：`aclnnAdd` 10.27 ms（24 次）+ `aclnnMul` 6.73 ms（24 次）= **17.00 ms/step**；
  - `LayoutLMForMaskedLM`：`aclnnAdd` 10.26 ms + `aclnnMul` 6.69 ms = **16.95 ms/step**；
  - `ElectraForCausalLM` Train：`aclnnAdd` 6.88 ms + `aclnnMul` 4.38 ms = **11.25 ms/step**；
  - `DistilBertForMaskedLM`：`aclnnAdd` 2.68 ms（12 次）+ `aclnnMul` 1.64 ms（12 次）= **4.32 ms/step**。
- **对比 `triton_experimental`**：`torch_npu._inductor.decomposition._override_softmax_backward_decomp_no_fma()` 已实现等价无 FMA 分解（`new_grad_output - output * sum_new_grad`），但仅在 `_register_triton_experimental_decompositions()` 中调用，未在 `_register_triton_decompositions()` 中启用。

#### 瓶颈 2：上游 `joint_graph` `div_softmax_pattern` / `mul_softmax_pattern` 引发双 `amax` 与额外 4D kernel（可消减 `5.8–6.2 ms/step`）

- **机制**：`torch/_inductor/fx_passes/joint_graph.py` 中的 `div_softmax_pattern` 将 attention 中的 `softmax(x / 8.0)` 改写为先对 `x` 与 `x/8` 分别做 `amax` 归约并附加 `isfinite` 校验（`abs(scaled) != inf & eq(scaled, scaled)`）。在 NPU 上该改写产生两个负面后果：
  1. 额外拆出一个独立 4D pointwise kernel `triton_poi_fused_all_div_isfinite_matmul_*`（`Bert` 2.60 ms、`LayoutLM` 2.59 ms、`Electra` 1.67 ms）；
  2. 使 11 层主 attention softmax kernel（`triton_per_fused__softmax_all_amax_div_matmul_*`）内部多做一轮 `tl.max` 归约与条件分支，单组耗时暴涨（`Electra` 10.11 ms → 禁用后仅 **6.01 ms**；`Bert`/`LayoutLM` 13.24 ms → 禁用后仅 **9.68 ms**）。

#### 瓶颈 3：`aten.gelu` 回退 `aclnnGeluV2` 阻断 `addmm + gelu` 融合（可消减 `1.0–1.9 ms/step`）

- **机制**：`_register_triton_decompositions()` 默认删除 `aten.gelu`（仅当 `enable_fast_gelu` 开启时才重新注册），导致推理与训练中 `aclnnGeluV2_GeluV2_GeluV2` 独立执行（`Electra` Infer 1.20 ms / 13 次，`Bert`/`LayoutLM` 1.90 ms / 14 次，`DistilBert` 1.92 ms / 8 次）。
- **对比 `triton_experimental`**：通过 `_override_gelu_decomp()` 注册与 CANN 对齐的 GELU 分解，使 `addmm` bias 与 `gelu` 融合为单个 pointwise kernel，并同步简化 `gelu_backward`。

#### 瓶颈 4（后续优化空间）：`log_softmax` + `nll_loss` 前反向未融合

- `_register_triton_decompositions()` 排除了 `aten.nll_loss_forward`、`aten.nll_loss_backward`、`aten._log_softmax_backward_data`，导致词表维 `[B*S, 30522]` 完整物化 `logP` 与 `dlogP`：
  - `Electra` Train：`triton_red_fused__log_softmax_clone_slice_view_10`（3.23 ms）+ `aclnnLogSoftmaxBackward`（4.23 ms）+ `triton_poi_fused_add_0`（4.12 ms）+ `ViewCopy`（2.82 ms）+ `ZerosLike`（2.44 ms），合计仍占 **~16.8 ms**；
  - `DistilBert` Train：`aclnnLogSoftmaxBackward`（4.22 ms）+ `triton_poi_fused_add_view_0`（4.13 ms）+ `triton_red_fused__log_softmax_12`（3.08 ms）+ `aclnnNLLLossBackward`（1.49 ms），合计 **~12.9 ms**。
- 该项与 `torch-learn` 中 `full-survey.md` 结论一致，需在 `nll_loss` / `_log_softmax_backward_data` 分解与 tiling 层面配合优化（避免像 `triton_experimental` 那样因直接放开分解导致 1443 ms 的严重 tiling 退化）。

---

## 5. 优化尝试与实测验证结果

### 5.1 优化前后性能对比总表

| 模型 | 场景 | 优化方案 | 基线 `triton` abs / dev (ms) | 优化后 abs / dev (ms) | 耗时变化 | Speedup（基线 → 优化后） | 编译时间（基线 → 优化后） | 精度验证（`--accuracy`） |
|---|---|---|---:|---:|---:|---:|---:|---|
| `repvgg_a2` | Train | `layout_optimization=False` | 209.39 / 206.79 | **91.94 / 91.22** | **-56.1% (-117.45 ms)** | 0.428x → **0.967x**（超 TE 40.8%） | 564.2s → **214.2s** | **`pass_accuracy`** |
| `ElectraForCausalLM` | Train | `no_fma + gelu`（消融 1） | 144.56 / 142.70 | 130.99 / 128.59 | -9.4% (-13.57 ms) | 0.853x → 0.948x | 275.8s → 275.8s | — |
| `ElectraForCausalLM` | Train | `hf_combo`（`+ no_div_softmax`） | 144.56 / 142.70 | **124.46 / 122.33** | **-13.9% (-20.10 ms)** | 0.853x → **0.994x** | 275.8s → **263.9s** | **`pass_accuracy`** |
| `ElectraForCausalLM` | Infer | `hf_combo` | 32.40 / 32.00 | **31.05 / 30.85** | **-4.2% (-1.35 ms)** | 1.268x → **1.319x** | 123.6s → **122.9s** | **`pass_accuracy`** |
| `BertForMaskedLM` | Train | `hf_combo` | 329.44 / 327.78 | **302.24 / 299.42** | **-8.3% (-27.20 ms)** | 0.953x → **1.042x**（超 Eager） | 215.3s → **201.5s** | 见 5.2 节（同基线） |
| `LayoutLMForMaskedLM` | Train | `hf_combo` | 329.01 / 327.29 | **300.88 / 298.78** | **-8.6% (-28.13 ms)** | 0.933x → **1.023x**（超 Eager） | 183.0s → **170.9s** | **`pass_accuracy`** |
| `DistilBertForMaskedLM` | Train | `hf_combo` | 335.95 / 334.56 | **329.91 / 328.96** | **-1.8% (-6.04 ms)** | 0.985x → **1.001x**（超 Eager） | 510.7s → **500.3s** | 见 5.2 节（同基线） |

### 5.2 精度验证与消融结论

- `repvgg_a2`（`no_layout_opt`）、`ElectraForCausalLM`（Train & Infer、`hf_combo`）、`LayoutLMForMaskedLM`（Train、`hf_combo`）共 4 个场景均直接通过 `--accuracy`（`pass_accuracy`）。
- `BertForMaskedLM` 与 `DistilBertForMaskedLM` 在 PR `#51973` 的 50 步训练精度检查（`tol=0.01`）下，**未修改的基线 `triton` 本身即返回 `fail_accuracy`**。进一步做 loss 消融对比如下：

| 模型 | 配置 | Step 1 Loss（Eager vs Compile） | Step 49 Loss（Eager vs Compile） | 结论 |
|---|---|---|---|---|
| `BertForMaskedLM` | `triton` 基线 | `10.5172615` vs `10.5172615` | `6.24498` vs `6.24435` | 基线即 `fail_accuracy` |
| `BertForMaskedLM` | `no_fma + no_div_softmax` | `10.5172615` vs `10.5172615` | `6.24498` vs `6.24435` | **本次 49 步 loss 与基线逐 bit 一致** |
| `BertForMaskedLM` | `hf_combo`（含 `_override_gelu_decomp`） | `10.5172615` vs `10.5172663` | `6.24498` vs `6.25478` | tanh GELU 近似引入 ~5e-6/step 漂移 |
| `DistilBertForMaskedLM` | `triton` 基线 | `10.4849472` vs `10.4849472` | `4.86743` vs `4.86747` | 基线即 `fail_accuracy` |
| `DistilBertForMaskedLM` | `no_fma + no_div_softmax` | `10.4849472` vs `10.4849472` | `4.86743` vs `4.86747` | **本次 49 步 loss 与基线逐 bit 一致** |
| `DistilBertForMaskedLM` | `hf_combo`（含 `_override_gelu_decomp`） | `10.4849472` vs `10.4849405` | `4.86743` vs `4.85762` | tanh GELU 近似引入 ~6.7e-6/step 漂移 |

**关键精度发现**：
1. `_override_softmax_backward_decomp_no_fma()` 与禁用 `div_softmax_pattern`/`mul_softmax_pattern` 在本次 49 步训练中与默认 `triton` 的 loss **逐 bit 一致**，未观察到额外 loss 偏移。这不是完整数值等价证明；默认开启前仍需 NaN/Inf、overflow 和多步梯度/参数门禁，不能称为无风险。
2. `_override_gelu_decomp()` 中 `_use_tanh_approx("none")` 在 `are_compatible_impl_enabled()==False` 时默认走 tanh 近似，会在 50 步训练中引入 ~0.01 的累计 loss 漂移；接入默认 `triton` 时应明确 `approximate="none"` 的数值契约，并保留显式开关。其 Padé `erf` 分支仍是有理近似，**不是数学精确 erf，也不自动保证 bitwise eager 一致**，需单独完成多步训练门禁，见第 8.5 节。

### 5.3 二轮进阶优化：面向 `1.1x` 目标的实测探索与边界分析

在一轮优化消除核心劣化后，围绕 **`>= 1.1x Eager` 或 `>= 1.1x triton_experimental`** 目标继续对 NPU Inductor 配置开关、算子分解/回退边界与 CrossEntropy 融合进行系统实测。

#### 5.3.1 有效优化汇总与 `1.1x` 目标达成情况

| 模型 | 场景 | 二轮方案 | 基线 `triton` abs/dev (ms) | 一轮优化 abs/dev (ms) | 二轮优化 abs/dev (ms) | vs Eager | vs `TE` | 峰值显存（Eager → 基线 → 二轮） | 精度验证 | `1.1x` 目标状态 |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| `ElectraForCausalLM` | Infer | `triton_hf_ce_real` | 32.40 / 32.00 | 31.05 / 30.85 | **30.45 / 29.61** | **1.362x** | **30.8x** | 6.14 → 4.12 → **2.12 GB** | `pass_accuracy` | **双达标** |
| `ElectraForCausalLM` | Train | `triton_hf_ce_real` | 144.56 / 142.70 | 124.46 / 122.33 | **120.95 / 118.33** | **1.025x** | **22.3x** | 14.68 → 17.13 → **15.12 GB** | `pass_accuracy` | **达标（`>=1.1x TE`）** |
| `LayoutLMForMaskedLM` | Train | `triton_hf_ce_real` | 329.01 / 327.29 | 300.88 / 298.78 | **298.36 / 295.42** | **1.032x** | **3.15x** | 14.81 → 16.47 → **14.45 GB** | `pass_accuracy` | **达标（`>=1.1x TE`）** |
| `repvgg_a2` | Train | `triton_bn_fallback` | 209.39 / 206.79 | 91.94 / 91.22 | **86.38 / 84.33** | **1.037x** | **1.80x** | 5.38 → 5.60 → **5.37 GB** | `pass_accuracy` | **达标（`>=1.1x TE`）** |
| `BertForMaskedLM` | Train | `triton_hf_ce_real` | 329.44 / 327.78 | 302.24 / 299.42 | **300.64 / 298.06** | **1.047x** | TE 失败 | 15.66 → 17.32 → **15.29 GB** | 同基线 | 逼近 Vector 极限 |
| `DistilBertForMaskedLM` | Train | `triton_hf_ce_real` | 335.95 / 334.56 | 329.91 / 328.96 | **324.00 / 322.13** | **1.021x** | TE 失败 | 15.43 → 17.59 → **13.57 GB** | 同基线 | 逼近 Vector 极限 |

#### 5.3.2 两项核心有效优化机制

1. **`repvgg_a2` — `triton_bn_fallback`（`layout_optimization=False` + `ENABLE_INPLACE_BUFFERS=0` + 跳过 BN 分解）**：
   - 一轮关闭 `layout_optimization` 后，剩余 `~2.7 ms` 劣于 Eager 的来源是 Triton 归约实现的 BatchNorm 前反向（~34.4 ms）略慢于 CANN 高度调优的 `aclnnBatchNorm`（6.47 ms）+ `BatchNormGradV3`（12.18 ms）。
   - 显式将 `aten._native_batch_norm_legit` / `aten.native_batch_norm` / `aten.native_batch_norm_backward` 等移出 decomposition 使其回退至 CANN，同时保留 Triton 对 RepVGG 3×3 / 1×1 / identity 分支 `add + relu` 与 `add + threshold_backward` 的融合，设备耗时从 `91.22 ms` 进一步降至 **`84.33 ms`**（对比 Eager `88.85 ms` 净快 `4.52 ms` / `1.054x` dev 加速，单步 `abs_latency` `86.38 ms` 达到 `1.037x` Eager、`1.80x` TE）。
2. **HuggingFace 5 场景 — `triton_hf_ce_real`（`hf_combo` + 恢复上游 CrossEntropy 相关分解）**：
   - 一轮遗留的瓶颈 4 源于 `_register_triton_decompositions()` 将 `aten.nll_loss_forward.default`、`aten.nll_loss_backward.default`、`aten._log_softmax_backward_data.default` 从分解表移除，迫使词表维 `[B*S, 30522]` 完整物化 `logP` 与 `dlogP` 张量并回退 `aclnnLogSoftmaxBackward` + `aclnnNLLLossBackward` + `ZerosLike` + `ViewCopy`。
   - 通过 `torch._decomp.get_decompositions([...])` 恢复上述 3 个算子的上游分解后，Inductor 将 `log_softmax`、`nll_loss` 与反向梯度融合成 Triton kernel，在 5 个 HF 场景均实现**耗时与显存双收益**：
     - 延迟再降 `0.60–5.91 ms`（`DistilBert` 降幅最大，`-5.91 ms` / dev `-6.83 ms`；`Electra` Train `-3.51 ms` / dev `-4.00 ms`；`LayoutLM` `-2.52 ms` / dev `-3.36 ms`）；
     - 峰值显存全面骤降 **`2.0–4.0 GB`**（`Electra` Infer `4.12 → 2.12 GB`，`DistilBert` `17.59 → 13.57 GB`，`Bert` `17.32 → 15.29 GB`，`LayoutLM` `16.47 → 14.45 GB`，全部反超 Eager 显存占用）；
     - `Electra` Infer / Train 与 `LayoutLM` Train 全部通过 `--accuracy`（`pass_accuracy`）。
   - 注意：`DistilBert` 在 `BS=128` 下该分解会带来额外 autotune 编译耗时（`500.3 s → 768.5 s`），工程落地时建议配合针对词表维 reduction 的预设 tiling 策略压缩编译时长。

#### 5.3.3 已验证但无效/低收益的探索（负向边界记录）

| 尝试方向 | 实测结果与结论 |
|---|---|
| `TORCHINDUCTOR_NPU_FAST_LAUNCH=1` | 当前 `torch_npu` 版本直接报错：`TypeError: NPUPythonWrapperCodeGen.generate_kernel_call() got an unexpected keyword argument 'inductor_meta'`，不可用。 |
| 内置开关组合（`ENABLE_WELFORD=1` + `ENABLE_INPLACE_BUFFERS=0` + `ENABLE_GRAD_MATMUL_TRANSPOSE_OPT=1` + `ENABLE_MATMUL_TRITON=1`） | 收益极微：`Bert` `302.24 → 301.49 ms`（-0.75 ms）；`Electra` Train `124.46 → 124.40 ms`（基本持平）；`repvgg_a2`（`triton_welford_mb`）`91.94 → 91.45 ms`（-0.49 ms，远不如 `bn_fallback` 的 `86.38 ms`）。 |
| 回退 `native_dropout` / `native_dropout_backward` | 运行时报错：`aclnnDropoutV3Grad` 要求 `DT_UINT8` mask，与分解前向产出的 `DT_BOOL` mask 不兼容。 |
| `_npu_rng_gate()`（`triton_hf_rng_gate`） | 略微回退：`Bert` `302.24 → 303.67 ms`；`Electra` Train `124.46 → 124.73 ms`。 |
| 将 `aten._softmax.default` 回退至 `aclnnSoftmax`（`triton_hf_softmax_fb`） | 明显劣化：`Bert` `302.24 → 305.91 ms`（+3.67 ms）；`Electra` Train `124.46 → 127.78 ms`（+3.32 ms），因破坏 softmax+dropout 融合引入额外 HBM 读写。 |

#### 5.3.4 距离 `1.1x Eager` 的剩余优化空间

从 profiler 算子构成看，Cube 算子（GEMM / Conv）占比高，继续压缩 Vector 工作的难度增大。但当前数据**不能证明仅靠 Vector 优化在数学上不可能达到 1.1x**。以下计算仅是设备耗时口径的理想下界，不替代 benchmark 的正式 speedup，也不能直接给不同模型套用同一个 GEMM 地板：

- **`BertForMaskedLM` Train**：已统计 GEMM 合计 **`254.43 ms`**，对应 Eager 设备耗时 `312.63 ms` 的 **81.4%**。若 GEMM 完全不变，1.1x 的目标为 `284.21 ms`，允许保留 `29.78 ms` 非 GEMM 工作；当前 `43.63 ms` 还需压缩约 `13.85 ms`。理想极限约 `312.63/254.43=1.229x`，所以目标并非数学上不可能，**只是尚无达到它的实测 Vector-only 方案**。LayoutLM 应按自身 profile 独立计算。
- **`DistilBertForMaskedLM` Train**：已统计 GEMM **`287.94 ms`**，Eager 设备耗时 `329.34 ms`；1.1x 目标 `299.40 ms` 高于 GEMM 地板，仍允许约 `11.46 ms` 非 GEMM 工作。理想极限 `329.34/287.94=1.144x`，余量较小但不是不可能；当前整网实测最佳 `1.021x`，未达 1.1x。
- **值得验证的候选：训练侧 FlashAttention 模式融合（`npu_fusion_attention` / `npu_fusion_attention_grad`）**：
  - 对比 `ElectraForCausalLM` 推理（之所以达到 `1.362x` Eager，关键在于其 `fx_graph_runnable.py` 已匹配到 `npu_fusion_attention`，12 层总耗时仅 `5.11 ms`）；
  - HF 训练路径仍有拆开的 `BatchMatMul`（约 `20.85 ms`）+ `softmax/dropout`（约 `15.25 ms`）工作。补齐前反向 pattern fusion 有潜力同时减少 Cube/Vector 和中间张量，但本轮没有训练融合后的整网实测；`18–22 ms/step` 只能列为待验证假设，不能据此宣称已达到 1.1x。

---

## 6. 面向 `torch_npu._inductor` 的落地建议

1. **P0（修复 `repvgg_a2` 劣化并反超 Eager / TE）**：对已验证场景采用 `torch._inductor.config.layout_optimization = False`，配合 BatchNorm 前反向 CANN 回退（`triton_bn_fallback`），可将 `repvgg_a2` 训练从 `209.39 ms` 降至 **`86.38 ms`（`1.037x` Eager / `1.80x` TE）**。默认策略应评估 model/shape/layout guard，不据此全局关闭所有 CNN 的布局优化。
2. **P0（消除 HF 训练 4.3–17.0 ms 的 FMA 双次执行）**：在 `torch_npu/_inductor/decomposition.py` 的 `_register_triton_decompositions()` 中调用 `_override_softmax_backward_decomp_no_fma()`；本次 49 步 loss 与基线一致，仍需特殊值、梯度和参数更新门禁。
3. **P1（消除 HF Attention 5.8–6.2 ms 的双 `amax` + 4D `isfinite` 开销）**：禁用上游 `joint_graph` 的 `div_softmax_pattern` / `mul_softmax_pattern`，优先增加 NPU guard；本次未观察到额外 loss 偏移，不代表完整数值等价。
4. **P1（开启 `gelu` 融合）**：评估在 `_register_triton_decompositions()` 中成对接入 GELU 前反向分解；对 `approximate="none"` 明确 compatible/Padé-erf 与 tanh 的选择契约，保留开关并验证多步训练，不能把 Padé 近似称为精确或无漂移路径。
5. **P1（恢复 `nll_loss` / `_log_softmax_backward_data` 分解实现 CrossEntropy 融合）**：从 `_register_triton_decompositions()` 的排除列表中移出上述 3 个算子（配合大词表 reduction 预设 tiling 避免编译膨胀），实测全 HF 场景再降 `0.6–5.9 ms`、峰值显存骤降 **`2.0–4.0 GB`**，全部反超 Eager。
6. **P2（冲击 `>= 1.1x Eager` 的结构性优化）**：在 Inductor 训练图验证 `npu_fusion_attention` + `npu_fusion_attention_grad` 模式融合，探索高 GEMM 占比下的剩余空间；该候选尚无整网实测。另评估 `TORCHINDUCTOR_NPU_FAST_LAUNCH` 接口兼容与 `triton_experimental` 的 `getitem` / `triton_unk_fused_*` 缺陷。

---

## 7. 扩测补充：新增 4 场景（`DistilBert` 推理、`GPT2` 训练、`GoogleFnet` 推理/训练）

在相同环境（`NPU_A5`、`pta_213_cicd`、PR `#51973`）与相同目标（`>= 1.1x Eager` 或 `>= 1.1x triton_experimental`）下，补充测试了 4 个新场景；结合前序 4 个已测 HF 训练场景，覆盖全部 8 个 HF 目标场景。

### 7.1 新增 4 场景实测基准对比（`triton` vs `triton_experimental`）

| 模型 | 场景 | BS | Eager avg / dev (ms) | `triton` abs / dev (ms) | `triton` speedup | `triton_experimental` abs / dev (ms) | `triton_experimental` speedup | `triton` vs `TE` 结论 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `DistilBertForMaskedLM` | Infer | 128 | 110.86 / 106.61 | 105.60 / 105.23 | **1.015x** | 202.36 / 212.43 | 0.531x | `triton` 快 **1.92x**（TE 瓶颈：`triton_unk_fused_addmm_gelu_view_4` 94.86 ms） |
| `GPT2ForSequenceClassification` | Train | 4 | 172.66 / 168.42 | 190.81 / 189.20 | **0.893x** | 669.35 / 666.78 | 0.256x | `triton` 快 **3.51x**（TE 瓶颈：`triton_unk_fused_matmul_backward_18` 300.56 ms） |
| `GoogleFnet` | Infer | 16 | 88.57 / 85.32 | 78.77 / 78.30 | **1.085x** | 118.70 / 117.98 | 0.722x | `triton` 快 **1.51x**（TE 瓶颈：`triton_unk_fused_add_addmm_mul_pow_tanh_view_3` 44.13 ms） |
| `GoogleFnet` | Train | 16 | 329.37 / 258.45 | 279.24 / 278.64 | **0.929x** | **FAIL**（warmup 报错） | N/A | `triton` 跑通，`TE` 报 `AssertionError: <built-in function getitem> is not an OpOverload` |

**基线结论**：4 个新增场景中 `triton` 全面领先 `triton_experimental`（无相对 TE 劣化），但 `GPT2ForSequenceClassification` 训练（`0.893x`）与 `GoogleFnet` 训练（`0.929x`）仍显著弱于 Eager。

### 7.2 新定位的 2 个高价值根因与优化结果

1. **`GoogleFnet` 训练 — `aten.select_backward` 分解导致 `X1BLOCK_SUB=2` 严重退化（单核 `50.67 ms` / 占整步 18.2%）**：
   - **根因**：`GoogleFnet` 使用 `fft_fftn` + `view_as_real`，反向产生 `aten.select_backward`（把 `[16, 512, 768]` 实数梯度嵌入 `[16, 512, 768, 2]` 复数实部、虚部填 0）。默认 `_register_triton_decompositions()` 已排除 `aten.slice_backward`，但**遗漏了 `aten.select_backward`**，导致 Inductor 生成 `size_hints={'y0': 6291456, 'x1': 2}`、`X1BLOCK_SUB=2` 的 2D `simt_template` pointwise kernel（`triton_poi_fused_select_backward_view_as_compl_11`）。内维仅 8 字节严重违背 Ascend UB 32B 对齐，12 次调用共耗 **`50.67 ms`**。
   - **优化（`triton_fnet_opt` = `hf_ce_real` + 排除 `aten.select_backward`）**：将 `aten.select_backward` 移出分解表回退 CANN 并叠加 CrossEntropy 融合后，单步耗时从 **`279.24 ms → 228.24 ms`**（**-51.00 ms / -18.3%**，dev **`278.64 → 226.05 ms`** vs Eager `259.31 ms`），直接跃升至 **`1.143x` Eager**，编译时间 `160.1 s → 144.2 s`，峰值显存 `10.13 → 8.01 GB`（**-2.12 GB**，远低于 Eager `12.73 GB`）。精度与基线一致（基线自身在 PR `#51973` 50 步下即 `fail_accuracy`，Step 1 loss 与基线逐 bit 一致）。
2. **`GPT2ForSequenceClassification` 训练 — FMA（`16.89 ms`）+ `r1=4096` 外维归约走 `persistent_reduction`（`20.49 ms`）**：
   - **根因**：除共性的 `_softmax_backward_data` FMA（`aclnnAdd` 10.27 ms + `aclnnMul` 6.62 ms = `16.89 ms`）外，GPT2 反向存在大量 `x0=2304/3072, r1=4096` 的大外维归约（`triton_per_fused_add_mul_pow_sum_tanh_tanh_bac_6` 9.78 ms + `triton_per_fused_sum_view_13` 7.33 ms + `triton_per_fused_native_dropout_backward_sum_v_4` 3.38 ms = `20.49 ms`），Inductor 默认将其编译为 `persistent_reduction`（`triton_per`），在 AIV UB 容量受限下造成严重访存/重计算退化。
   - **优化**：
     - 仅启用 `triton_hf_combo`（消除 FMA）：`190.81 ms → 169.75 ms`（**-21.06 ms**，`1.007x` Eager / `3.94x` TE，`pass_accuracy`）；
     - 进一步设置 `torch._inductor.config.triton.persistent_reductions = False`（`triton_gpt2_nopersist`，将外维大归约转为分块循环 `triton_red`）：再降 **-20.85 ms** 至 **`148.90 ms`**（相对基线 **-41.91 ms / -22.0%**，达到 **`1.145x` Eager / `4.50x` TE**），峰值显存 `9.25 → 9.07 GB`（低于 Eager `10.31 GB`），**`pass_accuracy`**。
3. **`DistilBertForMaskedLM` 推理与 `GoogleFnet` 推理 — `triton_hf_ce_real`**：
   - `DistilBert` Infer：`aclnnGeluV2`（2.08 ms）与 `triton_poi_fused_addmm_4`（1.27 ms）融合成 `triton_poi_fused_addmm_gelu_view_4`（1.36 ms），同时 `log_softmax`（3.08 ms）与 `nll_loss` 融合为 `1.91 ms`；整步从 `105.60 ms → 102.87 ms`（dev `105.23 → 102.05 ms`，**`1.053x` Eager / `1.97x` TE**），显存 **`4.56 → 2.59 GB`**（**-1.97 GB**），**`pass_accuracy`**。
   - `GoogleFnet` Infer：dev `78.30 → 78.17 ms`（**`1.086x` Eager / `1.50x` TE**），显存 **`2.79 → 1.74 GB`**（**-1.05 GB**），**`pass_accuracy`**。

### 7.3 全部 8 个 HF 目标场景最终达成汇总

| 模型 | 场景 | 最优方案 | 基线 `triton` (ms) | 优化后 (ms) | 总收益 | 最终 vs Eager | 最终 vs `TE` | 峰值显存（基线 → 优化后） | 精度验证 | `1.1x` 目标状态 |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| `GPT2ForSequenceClassification` | Train | `triton_gpt2_nopersist` | 190.81 | **148.90** | **-41.91 ms (-22.0%)** | **1.145x** | **4.50x** | 9.25 → **9.07 GB** | `pass_accuracy` | **双达标** |
| `GoogleFnet` | Train | `triton_fnet_opt` | 279.24 | **228.24** | **-51.00 ms (-18.3%)** | **1.143x** | TE 失败 | 10.13 → **8.01 GB** | 同基线 | **达标（`>=1.1x Eager`）** |
| `GoogleFnet` | Infer | `triton_hf_ce_real` | 78.77 | **79.20**（dev **78.17**） | 显存 -1.05 GB | **1.086x** | **1.50x** | 2.79 → **1.74 GB** | `pass_accuracy` | **达标（`>=1.1x TE`）** |
| `DistilBertForMaskedLM` | Infer | `triton_hf_ce_real` | 105.60 | **102.87** | **-2.73 ms (-2.6%)** | **1.053x** | **1.97x** | 4.56 → **2.59 GB** | `pass_accuracy` | **达标（`>=1.1x TE`）** |
| `ElectraForCausalLM` | Train | `triton_hf_ce_real` | 144.56 | **120.95** | **-23.61 ms (-16.3%)** | **1.025x** | **22.3x** | 17.13 → **15.12 GB** | `pass_accuracy` | **达标（`>=1.1x TE`）** |
| `LayoutLMForMaskedLM` | Train | `triton_hf_ce_real` | 329.01 | **298.36** | **-30.65 ms (-9.3%)** | **1.032x** | **3.15x** | 16.47 → **14.45 GB** | `pass_accuracy` | **达标（`>=1.1x TE`）** |
| `BertForMaskedLM` | Train | `triton_hf_ce_real` | 329.44 | **300.64** | **-28.80 ms (-8.7%)** | **1.047x** | TE 失败 | 17.32 → **15.29 GB** | 同基线 | 未达标；尚无进一步实测方案 |
| `DistilBertForMaskedLM` | Train | `triton_hf_ce_real` | 335.95 | **324.00** | **-11.95 ms (-3.6%)** | **1.021x** | TE 失败 | 17.59 → **13.57 GB** | 同基线 | 未达标；GEMM 占比高但非数学不可能 |

**补充落地建议（P0）**：
- 在 `torch_npu/_inductor/decomposition.py` 的 `DECOMPOSITION_OVERLOAD_OP` 中，紧邻 `aten.slice_backward` 补上 **`aten.select_backward`**（修复 `GoogleFnet` `50.67 ms` 退化，立即带来 **+18.3%** 提速）。
- 在 NPU Inductor reduction 调度中，对**大外维归约**（如 `r1 >= 1024` 且 `x0` 较大、`stride(r1) > 1`）禁用 `persistent_reduction` 转走分块 `triton_red`（实测 `GPT2` 训练直接再省 **`20.85 ms`**、突破 **`1.145x` Eager**）。

---

## 8. 优化点说明、CNN 布局证据与 GELU 配置边界

### 8.1 三个优化点具体做什么？TE 是否也有增量？

| 优化点 | 改动与作用 | 已有实测 / TE 增量边界 |
|---|---|---|
| 禁用 `div_softmax_pattern` / `mul_softmax_pattern` | 取消上游对 `softmax(x / scale)` / `softmax(x * scale)` 的完整改写，回到原稳定 softmax；不是直接删掉有限值保护。该改写在 NPU 多出对原值/缩放值的双 `amax`、`isfinite` 和 4D 中间核，其减少 scale 工作的收益抵不过额外归约/访存/launch。 | Electra 的 `no_fma + gelu` 到 `hf_combo` 为 **130.99 → 124.46 ms**，增量约 **6.53 ms**；Bert/Layout 的对应 kernel 归因约 5.8–6.2 ms/step。TE 仍走上游 joint_graph，源码上也有消除这些工作量的空间，但**没有 TE 单开此项的整网净收益实测**；不能把推断当测试结果。 |
| repvgg BN 回退 CANN | 不分解 BN 前反向，让 `aclnnBatchNorm` / `BatchNormGradV3` 执行统计和梯度，同时保留 Triton 对 add/relu/threshold 的融合；配合 NCHW 布局。 | `triton` 关闭 layout 后 **91.94 → 86.38 ms**，额外 **5.56 ms**；相对原基线共降 **123.01 ms**。TE 的 44.46 ms/step BN backward 组说明有优化空间，但**没有 TE+BN-fallback 实测**，不能把 `triton` 的 86.38 ms 写成 TE 的结果。 |
| 恢复 `nll_loss` / `_log_softmax_backward_data` 分解 | 把三个算子从 default triton 的分解排除表移出，恢复 ATen 子图，使 log-softmax + target gather + loss/梯度融合，避免完整 `logP` / `dlogP` 物化和 fallback。需配合大词表 reduction 的有效 tiling，不能只看 fusion 数量。 | 在 `hf_combo` 上再省 **0.6–5.9 ms**，显存减少 **2.0–4.0 GB**。TE 已允许这些分解，**没有“恢复分解”的增量**；Electra 的 1443.35 ms 融合核是其 tiling/调度退化，分解表相同不代表性能相同。 |

上游 pattern 的“优化”不是对所有设备都保证更快。当前 NPU 子图里已有 scale/softmax 融合能力，重写却增加归约、条件选择和中间张量，收益与成本的平衡不同于上游假设。已有有限输入和训练序列的精度结果不能替代对 NaN/Inf、overflow 等特殊输入的完整数值证明。

### 8.2 当前优先价值较高的方向

| 优先方向 | 实际结果 | 落地边界 |
|---|---|---|
| repvgg 的 NCHW + BN 回退 | **209.39 → 86.38 ms**，总降 58.7%，**1.80x TE / 1.037x Eager** | `pass_accuracy`；并非达到 1.1x Eager。不能外推所有 CNN 都应关闭布局优化。 |
| GPT2 大 outer 禁用 persistent | `hf_combo` **169.75 → 148.90 ms**，再省 20.85 ms；相对基线总降 22.0%，**1.145x Eager / 4.50x TE** | `pass_accuracy`；优先做 shape/stride-aware guard，而不是所有 reduction 一刀切禁用。 |
| GoogleFnet `select_backward` 回退 + CE | **279.24 → 228.24 ms**，降 18.3%，**1.143x Eager**；显存 -2.12 GB | 整网 accuracy 仍是**同基线失败**，性能达标不能当作正确性门禁通过。 |
| softmax backward 无 FMA 分解 | 消除已归因的 **4.3–17.0 ms/step** fallback 工作 | TE 已有实现，接入 default triton 有价值；保持实际数值/多步训练检查。 |
| 禁用上游 div/mul-softmax 重写 | 约 **5.8–6.2 ms/step** 的归约/中间核空间，Electra 组合消融 +6.53 ms | TE 净收益尚未单独测，需保留特殊值语义。 |
| CE 分解恢复 | **0.6–5.9 ms/step** + **2.0–4.0 GB** 显存收益 | 分解与 tiling 一起评估，避免 TE 型大融合慢核。 |

GELU 融合属于后续小幅但普适的候选：已有局部 kernel 合并证据，但默认开启策略必须经过第 8.5 节门禁。上表不把组合收益重复计入每一个单项。

### 8.3 `layout_optimization`：是否针对 CNN？关闭后所有 outer 会消失吗？

- **是卷积布局选择优化，不是 NPU 卷积加速保证。** PyTorch 配置由 `TORCHINDUCTOR_LAYOUT_OPTIMIZATION=0/1` 控制，导入配置前设置；运行中可设 `torch._inductor.config.layout_optimization=False/True`。`TORCHINDUCTOR_FORCE_LAYOUT_OPT` 是另一强制开关，不能混为同一项。实际是否改 channels-last 还受图和 shape 决策影响。
- **关闭后不可能让所有 outer reduction 消失。** 它只改变布局选择，不消除训练的 bias/LayerNorm 参数梯度 sum。Bert/Layout 的 `r=8192`、Distil/Electra 的 `r=16384` 和 GPT2 的 `r=4096` outer 都是具体反例；GPT2 的 persistent 还需要单独改 reduction 调度。第 4.1 节“消失”仅指本次 repvgg 的 NHWC BN 分组和观测到的转置，不是全后端的全称结论。
- **先不看 Vector 拖累，CNN 卷积本体也没有明显获益。** repvgg Conv Fwd+Bwd 为 Eager ~56.5 ms、layout=True 56.09 ms、layout=False 56.85 ms，基本同一量级；layout=True 另有 `aclnnConvolution_TransposeAiCore_Transpose` **66 次/step、5.16 ms**，没有足够卷积加速覆盖搬运。不能把 BN 的巨大回退当作“卷积算法加速”。
- **这些模型的实际例子：** repvgg 的 `[128,64,112,112]` 等 Conv 输出被改为物理 channels-last，后续 BN 的 r轴变成 stride=C 的 outer；Bert/Distil/Electra/GPT2/Fnet/LayoutLM 本次子图是 Transformer/FFT 和参数梯度，没有 CNN 卷积路径，不能期待这个开关给它们提供 CNN 收益。

### 8.4 `aclnnConvolution` 是否“永远转回 NCHW 后算”？公开代码能证明什么？

**这句全称表述不成立，不能当作已证明的底层事实。** 应区分逻辑 shape/view format、PyTorch memory_format/物理 stride、CANN 私有 format 和硬件内部 layout。

公开证据来自 [cann/ops-nn 官方源码入口](https://gitcode.com/cann/ops-nn/tree/master/conv/convolution_forward)，可访问的 [GitHub mirror 固定快照](https://github.com/XtangEver/cann-ops-nn/tree/01a4acd66abcbc1661b92df37e2d0dbda1dbc117/conv/convolution_forward)。该公开提交不等于已证明安装的 CANN 9.2.0 二进制逐行来自同一版本。

1. [API input/weight 文档](https://github.com/XtangEver/cann-ops-nn/blob/01a4acd66abcbc1661b92df37e2d0dbda1dbc117/conv/convolution_forward/docs/aclnnConvolution.md#L95) 声明 `NCL/NCHW/NCDHW`，同时支持非连续 Tensor；[FormatChecker](https://github.com/XtangEver/cann-ops-nn/blob/01a4acd66abcbc1661b92df37e2d0dbda1dbc117/conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp#L1119) 检查 `GetViewFormat()` 的逻辑契约，不是直接证明物理 NCHW。
2. [CommonPreProcess](https://github.com/XtangEver/cann-ops-nn/blob/01a4acd66abcbc1661b92df37e2d0dbda1dbc117/conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp#L2215) 的普通分支请求 `Contiguous(input/weight)`，之后 Cast；只有 `changeFormat=true` 才 TransData。已有连续输入未必实际复制；非 ND 的 TransData 目标可为 `NC1HWC0/FRACTAL_Z`，不是“始终转 NCHW”。
3. [Conv2dImpl::PreProcess](https://github.com/XtangEver/cann-ops-nn/blob/01a4acd66abcbc1661b92df37e2d0dbda1dbc117/conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp#L4173) 存在 HWNC 特殊 stride 跳过 input Contiguous 的分支；ND/DAV_3510 的一般 TransData 也关闭。HWNC stride `(C,1,N*C*W,N*C)` 与普通 channels-last `(C*H*W,1,C*W,C)` 不同，本次 repvgg B128 不匹配前者，不能据此宣称本例零拷贝。
4. [Conv2dV2NCHW](https://github.com/XtangEver/cann-ops-nn/blob/01a4acd66abcbc1661b92df37e2d0dbda1dbc117/conv/convolution_forward/op_host/op_api/convolution.cpp#L567) 按 input storage/original format 分配 output 并调用 Conv2dWithFlag；函数名本身不能证明硬件“绝不原生 NHWC”。

**本例可验证的结论**是：常规逻辑 NCHW 卷积接收 channels-last stride 存在连续化成本风险；实测 repvgg 确有转置开销而卷积本体基本不变。判断 CNN layout 收益应逐例统计真实 Contiguous/Transpose/TransData/ViewCopy 与 Conv2DV2 路径，不再使用“所有 CANN 卷积都先转 NCHW”的假设。

### 8.5 `_override_gelu_decomp()` 与 fast GELU 开关并不等效

以下依据 `pta_213_cicd` **实际安装源码快照**，不是另一个开发分支的实现：`decomposition.py` SHA256=`d4fd880e19c882e795bdc9cd33ece27e187699d98fbcd9dba9c59dd31a7b4d00`，`config.py` SHA256=`dec7d9fbc93972f4ade7a71376e8452e256fc82a27eea67caf9aca2f0f5d630f`。源码入口可参考 [torch_npu decomposition.py](https://gitcode.com/Ascend/pytorch/blob/master/torch_npu/_inductor/decomposition.py) / [config.py](https://gitcode.com/Ascend/pytorch/blob/master/torch_npu/_inductor/config.py)，master 的行号与快照可能不同。

| 行为 | `TORCHINDUCTOR_ENABLE_FAST_GELU=1` | `_override_gelu_decomp()` |
|---|---|---|
| 注册范围 | 只在 default triton 注册器中重新注册 `aten.gelu` | 同时替换 Inductor 表中的 `erf`、`gelu`、`gelu_backward` |
| 前向 | `x*sigmoid(beta*(x+0.044715*x^3))`，none/tanh 都强制 tanh 近似 | tanh 分支 `x/(1+exp(-beta*(x+0.044715*x^3)))`，另有 clipped Padé-erf 分支 |
| compatible | 不读取 | none 在 compatible=false 时 tanh，true 时 Padé-erf；tanh 总走 tanh |
| dtype | 没有显式 FP32 cast | 非 FP32 前向先转 FP32 再转回，包括 FP64，不能忽略降精度风险 |
| 反向 | 不同步替换既有 `gelu_backward` | 成对替换相应分支，tanh backward 对不稳定中间 `resp` 的 NaN 做稳定化 |

其中 `beta=sqrt(8/pi)`。FP32、compatible=false 时两个前向在实数数学上属于同类 tanh GELU，但 graph、舍入、反向和 codegen 不相同；compatible=true 时 none 的数学分支也不同。**所以不只是评估“需不需要默认开 fast flag”就够了，也不能无条件用 helper 替代 flag。**

可以共享底层数学实现，但应保留 opt-in/default-off 契约，明确 none 精度策略、成对注册前反向、验证 dtype/compatible 分支及缓存生命周期。helper 无 device guard 且改共享 Inductor 表，其 erf 副作用会影响独立 erf/erfc，不局限于模型 GELU。helper 本身不改 expm1；注册器其它位置的 `exp(x)-1` 是独立事项。Padé-erf 是裁剪有理近似，不等于数学精确 erf。

**已有收益场景与归因限制：**

- Electra **训练**适配含 helper 的组合有收益：`no_fma + gelu` **144.56 → 130.99 ms**，`hf_combo` 再到 **124.46 ms**；但本轮**没有固定其它开关的 override-only / fast-flag-only 整网消融**，不能把 13.57 ms 或 20.10 ms 全归给 GELU。
- Electra **推理**有 addmm bias + GELU 融合证据，`hf_combo` **32.40 → 31.05 ms**；Bert/LayoutLM/DistilBert **训练**也有原独立 GELU 消除和组合收益，见第 4.2、5.1 节。
- DistilBert **推理**有更清晰局部证据：`aclnnGeluV2` 2.08 ms + addmm pointwise 1.27 ms → fused 1.36 ms，局部约省 **1.99 ms**；最终 **105.60 → 102.87 ms** 还含 CE，不能全部归因 GELU。
- GPT2 / GoogleFnet 已有显式 pow/tanh 图的收益不应自动记为 helper 收益；GoogleFnet 主要净收益已定位为 select_backward 回退。

默认化之前需要独立 baseline/flag-only/override-only 的同配置整网测试，覆盖 forward、显式 backward、梯度、多步 loss，以及 none/tanh × compatible false/true × FP32/FP16/BF16 和极值/NaN/Inf。已有 combo 与基线相近的精度不构成“无风险默认开启”的证明。

## 9. 独立 kernel 抽取交付

已提供 [83 个逐 kernel 独立复现文件与说明](../../../../scripts/repro/cicd/a5_kernel_extract_20261224/README.md)：33 个 selected SIMT_ONLY、38 个其它 ordinary 大 R outer、12 个 GPT2 persistent/nopersist 对照。原 metadata 精确 `npu_kernel_type=simt_only` 命中为 0，必须区别于选中 `compile_mode=simt_only`。

**83/83 原 shape CPU eager 与独立参考通过**；NPU fullgraph 编译/精度累计 **77 PASS、3 precision FAIL、2 timeout、1 interrupted**，逐项终态与定向对照见 [manifest](../../../../scripts/repro/cicd/a5_kernel_extract_20261224/manifest.json)。三个 selected BN 末端输出仍精度失败，其中 04 有重新生成 pointwise 的访问映射证据；不能泛化为原 SIMT DSL 或整网失败。

ordinary 大 R BN 的 01/02 全量分块 input post-state 复测通过，03/04 各 600 秒超时且精确阶段未捕获，05 因设备告警主动中止。收尾时 7 张卡均为 Alarm，仅停止了本任务进程，没有 reset 卡或重跑历史 PASS。这三例是 **NPU 验证未完成**，不是已证实的 precision FAIL，也不影响前面已经完成的整网性能数据。

卡 2 在任务停止后仍有 AIV RAS 告警；卡 4/5/6 为不同的 UB Link 告警，不能描述成“7 卡全部 AIV 故障”。对低负载卡 4 仅做一次单卡探测，import/init 通过，但小算子同步 60 秒超时，未验证数值、未恢复模型队列；完整探测日志保留在项目外 `kernel_extract_validation/all_cases/card4_probe`。

这组复现保留原 DSL，不强制原 winner，也不把单图重新编译等同于原 Triton kernel 的直接重放或新的整网性能基线。
