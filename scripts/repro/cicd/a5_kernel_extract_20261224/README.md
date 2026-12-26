# NPU_A5 CICD 逐 kernel 独立复现集

本目录抽取现有性能/精度实验的真实 kernel 子图，包含 **83 个独立 Python 文件**。每个文件都有 `eager_forward`、确定性输入、显式 `torch.compile(eager_forward, backend="inductor", fullgraph=True, dynamic=False)`、原格式 `ORIGINAL_DSL`、原 Graph fragment、实际 launch 与来源 SHA256。

完整名称与文件对应关系见 [kernel_index.md](kernel_index.md)，机器可读清单见 [manifest.csv](manifest.csv) / [manifest.json](manifest.json)。整网性能、优化组合和数值边界见 [性能报告](../../../../docs/issue-logs/cicd/performance/a5-triton-vs-triton-experimental-20261224.md)，这里不把合成小图计时当作整网性能。

## 1. 必须区分的 SIMT 条件

扫描原实验的 69 个模型/场景/variant 分组、2000 条 generated kernel metadata：

- **严格 `npu_kernel_type == "simt_only"`：0 条。** 本次捕获集合没有满足这个精确字段的 kernel，不能把其它字段改名冒充。
- **已选中 `best_config.compile_mode == "simt_only"`：41 条来源记录，按模型 + 场景 + function body 去重后 33 个文件。** 它们的原始 `npu_kernel_type` 均为 `simd_simt_mix`；HF 来源也核对了 compiler metadata 的 `compile_mode=simt_only` / `is_pure_simt=true`。
- 因此目录命名为 `selected_simt_only/`，而不是声称原 metadata 是 `simt_only`。原 winner 配置和 DSL 均保留，不强行改写。
- 33 个文件全部来自 `acc_runs`：HF batch 1、repvgg batch 8。它们不是原 performance-run 的 batch，也不是选中模式在大 batch 上的性能证明。

6 个 hidden=768 的 persistent embedding DSL 将 `R1BLOCK_SUB` **固定为 1024，不是函数参数**，但原 `.best_config` 仍记录 512。本目录忠实保留两者，不能把配置里的 512 说成这些原 DSL 的实际 tile。两个 Electra embedding 的固定值为 128；三个 CE kernel 的 `R1BLOCK_SUB` 则是真正的 constexpr 参数。

## 2. 大 R 的 outer / persistent 不只取交集

本次把“大 R”明确为 **归约轴乘积 `r_product >= 4096`**。outer 依据实际访问布局判定，例如 `axis_names=['x0','r1']`、`low_dims={0}`、地址 `x0 + C*r1`；不是只搜 `ReductionHint.OUTER`。原 hint 为 `DEFAULT` 的 kernel 同样可以是 outer。

| 目录 | 文件数 | 原始场景和用途 |
|---|---:|---|
| `selected_simt_only/` | 33 | 原 winner 为 SIMT_ONLY：HF 11 + repvgg 22 |
| `outer_large_r/` | 38 | baseline `triton` 的普通大 R outer：HF 33 + repvgg NHWC BN 5 |
| `outer_persistent/` | 12 | GPT2 4 类子图 × baseline / hf_combo / nopersist 三个 variant，8 persistent + 4 ordinary 对照 |
| **合计** | **83** | 每个文件可单独运行，不依赖其它复现文件 |

大 R outer 合计 50 个文件，保留 baseline 的全部 42 个定义，并额外保留 GPT2 的 8 个优化/对照定义。不是 50 种不同数学计算。普通 outer 以 baseline 为准，没有重复打包所有其它优化 variant。整个 metadata 捕获集合中大 R persistent 只有 GPT2 的 8 个原定义，均已保留；其余模型大 R outer 是普通 `triton_red`，不伪装为 persistent。

| 模型 | 场景 | selected SIMT | ordinary 大 R outer | GPT2 对照组 | 总数 |
|---|---|---:|---:|---:|---:|
| BertForMaskedLM | 训练 | 1 | 6 | 0 | 7 |
| DistilBertForMaskedLM | 推理 | 2 | 0 | 0 | 2 |
| DistilBertForMaskedLM | 训练 | 1 | 6 | 0 | 7 |
| ElectraForCausalLM | 推理（前序场景） | 2 | 0 | 0 | 2 |
| ElectraForCausalLM | 训练 | 1 | 9 | 0 | 10 |
| GPT2ForSequenceClassification | 训练 | 0 | 0 | 12 | 12 |
| GoogleFnet | 推理 | 2 | 0 | 0 | 2 |
| GoogleFnet | 训练 | 1 | 6 | 0 | 7 |
| LayoutLMForMaskedLM | 训练 | 1 | 6 | 0 | 7 |
| repvgg_a2 | 训练（前序场景） | 22 | 5 | 0 | 27 |
| **合计** | | **33** | **38** | **12** | **83** |

没有匹配文件不表示该模型没有归约，只表示对应捕获集合没有满足筛选条件的实例。

### 保留的 performance-run 输入

- Bert / LayoutLM / GoogleFnet：`16*512`，`r=8192`；DistilBert：`128*128`，`r=16384`；Electra：`32*512`，`r=16384`。
- GPT2：batch 4、sequence 1024、`r=4096`。编号 01 是 GELU 后 bias sum，02 是 LN 参数梯度双输出，03 是 dropout 后 bias sum，04 是 QKV cat 的 bias sum。
- repvgg NHWC BN：batch 128，输入依次为 `[128,64,112,112]`、`[128,96,56,56]`、`[128,192,28,28]`、`[128,384,14,14]`、`[128,1408,7,7]`，真实 channels-last stride；`r=1605632/401408/100352/25088/6272`。
- 最大词表 sum 输入约 2 GB，未缩 batch、sequence、shape 或 stride。CPU float64 参考分块计算只是节省参考内存，不改变输入或小图。

## 3. 子图边界与数据来源

输入以真实首次 `.run(...)` 的 load/store 闭包为准，不直接相信混入相邻 kernel 的 Graph fragment：

- 训练 embedding/LN：返回 `embedding_sum、mean、normalized、rstd`；名称中带 dropout 不代表本 kernel 执行 dropout。外部 NPU dropout 排除。推理 embedding/LN 只返回实际 store 的 normalized。
- 三个 CE：仅返回 **per-token loss + int64 valid indicator**，不是 scalar loss 或完整 log-softmax。Electra 保留 logits `[0,511)` 与 labels `[1,512)` 的 causal shift，scalar loss reduction 属于下一核。
- LayoutLM：bbox 是真实输入，返回 height、width、embedding_sum、mean、normalized、rstd 六项；token-type row0 按 DSL 恢复，不把重复 placeholder 误当其它输入。
- 普通大 R / GPT2：只有 load + sum 的 GELU/dropout-named kernel 接收已算好的梯度，不再重复相邻 GELU/dropout backward；LN 参数梯度只返回真实 weight/bias 输出。
- GoogleFnet `triton_red_fused_add_mul_native_layer_norm_bac_3` **确实在本核重算 tanh-GELU 前向**，保留对应 pow、常量、tanh 后再计算 LN 参数梯度。Electra `...native_dropout_backward_nativ_21` **确实读取 saved bool mask**，保留 `mask.float()*1/0.9`。不能统一删掉所有名称中的算术。
- repvgg：逐 DSL tmp 算术恢复 BN/阈值/归约，保留 running-stat 原位更新和实际 launch 别名；只返回真实最终 stores。NHWC 前 4 核有 5 个 stores，最后一个有 4 个。

全部输入是固定 seed 的 **确定性合成值**，不是真实训练 tensor dump。保留原 shape/stride/dtype、合法词表/位置索引、ignore_index、saved mask 和正 rstd；不声称复现数据相关问题或完整训练更新过程。训练目录中的 `eager_forward` 是捕获的 forward/backward kernel 子图，不需要再对其调用 backward。

## 4. 独立运行

普通 CPU/CUDA 运行只需要对应 PyTorch，NPU 注册只在选择 NPU 时导入。NPU 使用已安装 `torch_npu` 和 Triton-Ascend，不重新安装软件。

```bash
cd <torch-learn>/scripts/repro/cicd/a5_kernel_extract_20261224

python selected_simt_only/BertForMaskedLM/training/triton_hf_combo/kernel_01.py --device cpu
python outer_large_r/ElectraForCausalLM/training/triton/kernel_09.py --describe

# 只导出原 DSL，并描述来源；--describe 避免同时执行大输入 eager
python outer_persistent/GPT2ForSequenceClassification/training/triton/kernel_01.py \
  --describe --dump-dsl /tmp/gpt2_original_dsl.py

# 在 NPU_A5 的 pta_213_cicd 环境加载后，选择健康空闲物理卡
source /home/l30023782/PTA_213/torch_bench/pta_213_cicd/env.sh
export ASCEND_RT_VISIBLE_DEVICES=2
export TORCHINDUCTOR_NPU_BACKEND=default
python outer_persistent/GPT2ForSequenceClassification/training/triton/kernel_01.py \
  --device npu:0 --compile

# 对同一子图额外禁用 persistent；不是固定原 kernel launch
python outer_persistent/GPT2ForSequenceClassification/training/triton/kernel_01.py \
  --device npu:0 --compile --disable-persistent-reductions

# 原 no_layout_opt 用例默认恢复 layout=False；可显式做 layout 对照
python selected_simt_only/repvgg_a2/training/triton_no_layout_opt/kernel_04.py \
  --device npu:0 --compile --layout-optimization 0
```

这里 `npu:0` 是进程逻辑卡号，不是物理卡 0。这套安装版本中 benchmark 的 `--npu-backend triton` 对应环境值 `TORCHINDUCTOR_NPU_BACKEND=default`。示例卡号不是永久占卡指令，运行前仍需检查 Health 和负载。

8 个 GPT2 persistent 文件和 4 个 nopersist 对照会自动应用其 `persistent_reductions` 设置。不要给整套统一添加 `--disable-persistent-reductions`，否则消除了对照。`--layout-optimization 0/1` 覆盖文件记录的原配置；normal 大 R baseline 恢复 True，selected repvgg no_layout_opt 恢复 False。

### 批量校验

```bash
# 本地无需 torch：AST、入口、原 DSL SHA256、单一目标函数、显式 compile 调用
python validate_cases.py --syntax-only

python validate_cases.py --device cpu \
  --output /tmp/kernel_cpu.json --log-dir /tmp/kernel_cpu_logs
python validate_cases.py --device npu:0 --compile --timeout 600 \
  --output /tmp/kernel_npu.json --log-dir /tmp/kernel_npu_logs

# 按路径或完整 kernel 名称筛选
python validate_cases.py --device npu:0 --compile --case '^outer_large_r/'
```

每例在独立子进程运行；默认 `atol=rtol=1e-4`，CLI 可显式传入并记录。compile 比较前重新 seed/构造输入，比较全部返回值和输入 post-state，不用放宽精度或缩 shape 换 PASS。日志、缓存和原始生成 wrapper 保持在项目外。

## 5. 验证结果与限制

- **83/83 AST、原 DSL SHA256、CPU eager 和独立参考通过。** HF 用 functional embedding/LN/CE 参考；27 个 BN 用原 DSL 的全 extent CPU tl emulation；GPT2 和其它普通 outer 用分块 float64 数学参考。CPU 数学参考不是原 selected tile 的直接执行。
- 数值参考中已记录的最大绝对误差为 `3.83808e-5`；容差均为 `atol=rtol=1e-4`，未放宽。
- NPU fullgraph 编译/精度累计 **77 PASS、3 precision FAIL、2 timeout、1 interrupted**；逐项终态和保留的复测历史见 [manifest.json](manifest.json)。历史 PASS 未因设备告警重新运行，不把 CPU PASS 或语法 PASS 冒充 NPU PASS。

| 类别 | PASS | precision FAIL | timeout | interrupted |
|---|---:|---:|---:|---:|
| selected SIMT_ONLY | 30 | 3 | 0 | 0 |
| ordinary 大 R outer | 35 | 0 | 2 | 1 |
| GPT2 persistent/nopersist | 12 | 0 | 0 | 0 |
| **合计** | **77** | **3** | **2** | **1** |

- ordinary repvgg `kernel_01/02.py` 的原 shape 编译、返回值和全量分块 input post-state 复测 PASS；01 首轮全张量比较的 runtime 错误已由这一复测覆盖，历史证据仍保留。比较在 NPU 上分块执行，未缩输入或改成 CPU 比较。
- ordinary repvgg `kernel_03/04.py` 各在 600 秒超时，**没有完成 NPU 精度检查**。03 的 CANN 日志记录设备任务同步等待，没有 Python traceback；该进程启动后无新 Python wrapper，未找到匹配 shape 的 wrapper。精确 Python phase 未捕获，不能归因于 compiled kernel、post-state 比较或精度错误。
- 2026-12-26 18:07（UTC+8）收尾时 7 张卡均显示 Alarm，因而停止本任务的 `kernel_05.py` 和后续重复验证队列，05 记为 `interrupted`，不伪记 timeout/FAIL。仅终止经 PID、命令行与父子关系确认的本任务进程，没有重置设备或操作其他用户任务；告警与超时之间的因果关系尚未证实。
- 停止本任务后，卡 2 仍有 AIV RAS `80CB800A/80CB8001` 告警；卡 4/5/6 的告警类型不同，为 UB Link Establishment Failure，不能统称为 AIV 故障。另仅对低负载卡 4 做了一次独立单卡探测：import/init 成功，提交 `randn(128,128)+sum` 后在 synchronize 处 60 秒超时（退出 124），未完成 CPU 值检查，因此不能视为健康卡或恢复模型队列。探测证据保存在项目外 `all_cases/card4_probe`，未重试或轮流占用其它卡。
- selected repvgg `kernel_04/06/08.py` 的三分支 BN + ReLU 子图在 NPU 重编译时出现最后输出精度失败，其 CPU 原 DSL 参考通过。定向恢复 `layout=False` 以及额外 `ENABLE_INPLACE_BUFFERS=0` 后仍失败，不能称为已修复。
- 04 的新生成 pointwise 将 NCHW `[8,96,56,56]` 的 channel 按 `flat%96` 取值，而正确是 `(flat//3136)%96`。这是**重新编译小图的访问映射证据**，不是原保存 SIMT_ONLY DSL 被证明错误，也不能仅凭它断言全模型失败。
- `--compile` 是重新 codegen/autotune 的 eager 子图入口，不强制原 winner、原 tile、原 fusion 数量或 `simt_only` 模式。`ORIGINAL_DSL` 只是保存的原始来源，未声称已直接重放原 Triton launch 或测得单核性能。

NPU 验证使用 `NPU_A5` 健康卡 2（逻辑 `npu:0`）、`pta_213_cicd`：torch `2.13.0+cpu`、torch_npu `2.13.0.dev20261111`、Triton `3.6.0`、CANN `9.2.0`；这是功能/精度检查，不是新增整网性能实验。

原 benchmark 提交 `9764ffd7be6e2580f0aaadc6d81ab4a397fa338d` + PR #51973 `58adcc82db2bc0d53297c3bd56ed90565cc67107`。完整原 wrapper、FX、compiler metadata、CPU/NPU 日志和缓存仍保存在项目外：

- 远端原实验：`/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224`；统一 NPU 检查：其 `kernel_extract_validation/all_cases` 子目录。
- 本地 staging：`C:/Users/64905/Documents/repos/Ascend/data/a5_kernel_extract_20261224`。
- 每文件 `ARTIFACT` 和总 manifest 保留具体来源路径、SHA256、实际 launch、语义修正与验证范围；运行不依赖这些原文件继续存在。
