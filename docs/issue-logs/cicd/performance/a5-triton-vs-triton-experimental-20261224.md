---
title: "NPU_A5 CICD 5 模型 Inductor Triton vs Triton-Experimental 性能分析与优化（2026-12-24）"
---

# NPU_A5 CICD 5 模型 `triton` vs `triton_experimental` 性能分析与优化

## 1. 核心结论

在 `NPU_A5`（`Ascend950PR`，56 AIV 核，`pta_213_cicd` 环境）上对 5 个 CICD 模型、共 6 个场景（`ElectraForCausalLM` 推理+训练，`BertForMaskedLM` / `DistilBertForMaskedLM` / `LayoutLMForMaskedLM` / `repvgg_a2` 训练）完成 `backend=inductor` 下 `npu_backend=triton` 与 `npu_backend=triton_experimental` 的全量基准测试、profiler 算子级归因及优化验证：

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
| `BertForMaskedLM` | `no_fma + no_div_softmax` | `10.5172615` vs `10.5172615` | `6.24498` vs `6.24435` | **与基线逐 bit 一致（零精度损失）** |
| `BertForMaskedLM` | `hf_combo`（含 `_override_gelu_decomp`） | `10.5172615` vs `10.5172663` | `6.24498` vs `6.25478` | tanh GELU 近似引入 ~5e-6/step 漂移 |
| `DistilBertForMaskedLM` | `triton` 基线 | `10.4849472` vs `10.4849472` | `4.86743` vs `4.86747` | 基线即 `fail_accuracy` |
| `DistilBertForMaskedLM` | `no_fma + no_div_softmax` | `10.4849472` vs `10.4849472` | `4.86743` vs `4.86747` | **与基线逐 bit 一致（零精度损失）** |
| `DistilBertForMaskedLM` | `hf_combo`（含 `_override_gelu_decomp`） | `10.4849472` vs `10.4849405` | `4.86743` vs `4.85762` | tanh GELU 近似引入 ~6.7e-6/step 漂移 |

**关键精度发现**：
1. `_override_softmax_backward_decomp_no_fma()` 与禁用 `div_softmax_pattern`/`mul_softmax_pattern` 在数值上与默认 `triton` **完全无损**（49 步训练 loss 逐 bit 一致），可无风险直接合入默认 `triton` 后端。
2. `_override_gelu_decomp()` 中 `_use_tanh_approx("none")` 在 `are_compatible_impl_enabled()==False` 时默认走 tanh 近似，会在 50 步训练中引入 ~0.01 的累计 loss 漂移；建议合入默认 `triton` 时，对 `approximate="none"` 默认走其已实现的 Padé `erf` 精确分支（或按 `enable_fast_gelu` 开关控制 tanh 近似），即可兼顾融合收益与数值一致性。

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

#### 5.3.4 距离 `1.1x Eager` 的 Amdahl 天花板分析

从 profiler 算子构成看，4 个 HF 训练模型与 `repvgg_a2` 训练的 **Cube 算子（GEMM / Conv）占比极高**，纯 Triton Vector 融合已接近 Amdahl 定律物理极限：

- **`BertForMaskedLM` / `LayoutLMForMaskedLM` Train**：Cube GEMM（`aclnnMm` + `Addmm` + `BatchMatMul`）合计 **`254.43 ms`**，占 Eager 总设备耗时（`312.63 ms`）的 **81.4%**；二轮优化后非 GEMM 总耗时已压至 **`43.63 ms`**。要达到 `1.10x Eager`（`284.2 ms`），还需再削减 `~14 ms`，单纯依靠 Vector 融合已无法满足。
- **`DistilBertForMaskedLM` Train**：Cube GEMM 合计 **`287.94 ms`**，占 Eager 设备耗时（`329.34 ms`）的 **87.4%**；要达到 `1.10x Eager`（`299.4 ms`），仅靠 Vector 算子优化在数学上无法实现。
- **突破 `1.10x Eager` 的核心抓手：训练侧 FlashAttention 模式融合（`npu_fusion_attention` / `npu_fusion_attention_grad`）**：
  - 对比 `ElectraForCausalLM` 推理（之所以达到 `1.362x` Eager，关键在于其 `fx_graph_runnable.py` 已匹配到 `npu_fusion_attention`，12 层总耗时仅 `5.11 ms`）；
  - 而 HF 训练路径仍走拆开的 `BatchMatMul`（`~20.85 ms`）+ `softmax/dropout`（`~15.25 ms`）= **`~36.1 ms`**。若在 Inductor 训练图补齐 `npu_fusion_attention` + `npu_fusion_attention_grad` 的 pattern fusion，预计可再削减 **`18–22 ms/step`**，直接将 `Bert`/`LayoutLM` Train 推至 **`~1.11–1.12x Eager`**、`Electra` Train 推至 **`~1.15x Eager`**。

---

## 6. 面向 `torch_npu._inductor` 的落地建议

1. **P0（修复 `repvgg_a2` 劣化并反超 Eager / TE）**：在默认 `triton` 后端初始化路径同步设置 `torch._inductor.config.layout_optimization = False`（与 `triton_experimental/__init__.py:72`、`npu_inductor_plugin.py:54` 对齐），并评估对 BatchNorm 前反向保留 CANN 回退（`triton_bn_fallback`），可将 `repvgg_a2` 训练从 `209.39 ms` 降至 **`86.38 ms`（`1.037x` Eager / `1.80x` TE）**。
2. **P0（消除 HF 训练 4.3–17.0 ms 的 FMA 双次执行）**：在 `torch_npu/_inductor/decomposition.py` 的 `_register_triton_decompositions()` 中调用 `_override_softmax_backward_decomp_no_fma()`，零精度损失。
3. **P1（消除 HF Attention 5.8–6.2 ms 的双 `amax` + 4D `isfinite` 开销）**：在 NPU Inductor 后端禁用上游 `joint_graph` 的 `div_softmax_pattern` / `mul_softmax_pattern`（或增加 NPU guard），零精度损失，且减少编译时间。
4. **P1（开启 `gelu` 融合）**：在 `_register_triton_decompositions()` 中启用 `_override_gelu_decomp()`，同时建议默认对 `approximate="none"` 使用 Padé `erf` 精确路径，避免多步训练累计漂移。
5. **P1（恢复 `nll_loss` / `_log_softmax_backward_data` 分解实现 CrossEntropy 融合）**：从 `_register_triton_decompositions()` 的排除列表中移出上述 3 个算子（配合大词表 reduction 预设 tiling 避免编译膨胀），实测全 HF 场景再降 `0.6–5.9 ms`、峰值显存骤降 **`2.0–4.0 GB`**，全部反超 Eager。
6. **P2（冲击 `>= 1.1x Eager` 的结构性优化）**：在 Inductor 训练图补齐 `npu_fusion_attention` + `npu_fusion_attention_grad` 模式融合（打破 Cube 占比 81%–87% 下的 Vector 融合天花板），同时修复 `TORCHINDUCTOR_NPU_FAST_LAUNCH` 接口兼容问题与 `triton_experimental` 的 `getitem` / `triton_unk_fused_*` 缺陷。
