---
title: "PR !51443 的 NPU 归约代码生成、cat 行尾保护与 autotune 计时"
---

# PR !51443 的 NPU 归约代码生成、cat 行尾保护与 autotune 计时

LayerNorm 的输出与 eager 一致，原生 NPU kernel 仍可能编译失败。调度器捕获异常后可以换一条路径完成计算。
[Ascend/pytorch !51443][pr]（[Issue #6767][issue]）涉及三种情况，各有不同的验证方法。

| 场景 | 触发条件与症状 | 如何确认修改生效 |
| --- | --- | --- |
| 归约代码生成 | 循环缩进或张量形状错误，调度器转入 no-linear 路径 | 禁止回退，核对生成的循环和掩码，与 eager 比较 |
| 带掩码的 `cat` | 历史样本中，FP16 行步长未对齐，行尾有效数据变成零 | 逐元素核对结果，同时确认非对齐行和对齐行的选型 |
| Autotune 批量计时 | 缺少预加载库仍调用 MSPTI，抛异常并反复打印警告 | 统计两个计时器的实际调用次数，并检查返回值 |

2026-12-12 在 Ascend 950 上，PR 头 `0adfea9b5d` 与 master `530ca48d9d` 的试合并通过 37 项，
5 项沿用已有跳过标记。PR 头另在进程启动时打开 Welford、关闭 LayerNorm V4，10 项全部通过。
两轮有重叠，验证范围和调优限制见文末。

## 归约代码生成

### 从调度器回退找到原始错误

连续 FP16 输入 `[400, 4, 8192]` 的步长为 `(32768, 8192, 1)`。沿末维做 LayerNorm 时，
每个批次 `y0` 有 4 组 `x1`。每组先遍历 8192 列 `r2` 计算统计量，再遍历一遍完成归一化和写回。
地址偏移为 `32768*y0 + 8192*x1 + r2`。

`NPUTritonScheduling` 生成 Triton 源码（下称 DSL）后，通过 [`make_ttir_for_check()`][ttir]
构造中间表示 TTIR。若源码解析或 TTIR 构造失败，[调度器][scheduler] 恢复缓冲区状态并重新分组，
交给 `NPUNoLinearTritonScheduling` 生成后备 kernel。此时最终的 `output_code.py` 只留下成功的实现。
排查时可在调度器的 debug 日志中搜索下列消息，并查看随附的原始异常。

```text
index codegen for node %s failed, falling back to no-linear codegen
```

[2026-12-02 的设备记录](npu-reduction-codegen-fallback-fixes.html) 保留了上述输入的两次编译失败。
当时一个数据块（tile）覆盖全部 4 组，`no_loop_axis=[1]` 表示 `x1` 省去了循环。
外层只生成了 `y0` 循环。旧实现按外轴数恢复第二遍遍历的缩进，多算了一层，触发
`IndentationError: unexpected indent`。以下两段为同一位置的历史 DSL 摘录。

基线 `0198c30dd1` 最终回退到 `Grid1D`，出错的原生源码如下。

```python
        tmp9 = tmp7.reshape(Y0BLOCK_SUB, X1BLOCK_SUB, 1)
            for loop_r2 in range(loops_r2):
                r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[None,None,:]
```

修复版 `36377c94dd` 使用 `GridNpu`，第二遍循环与统计量赋值处在同一层。

```python
        tmp9 = tmp7.reshape(Y0BLOCK_SUB, X1BLOCK_SUB, 1)
        for loop_r2 in range(loops_r2):
            r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[None,None,:]
```

仅修正缩进后，TTIR 构造又报 `reshape() cannot change total number of elements in tensor`。
掩码（mask）标识哪些位置有效。`x1` 全部有效，省去它的掩码后，`r2_mask & y0_mask` 的形状为
`[Y, 1, R]`。目标为 `[Y, 4, R]`，每个布尔值要用于四组，`reshape` 无法增加元素数。

!51443 中的 [`codegen_body()`][depth] 用 `_emitted_loop_axes` 记录首遍实际生成循环的轴，
按记录恢复缩进。[单归约轴的掩码][mask] 通过 `tl.broadcast_to` 扩展到计算值的形状。
本轮用 FP32 `x - x.mean(-1, keepdim=True)` 单独验证这一布局。同样的输入形状生成了
`GridNpu` 和 `no_loop_axis=[1]`，通过 eager 对照。[该用例][plain] 检查了下面这条设备 DSL 中的广播。

```python
            _tmp2 = tl.where(tl.broadcast_to((r2_mask & y0_mask), [Y0BLOCK_SUB, X1BLOCK_SUB, R2BLOCK_SUB]), tmp3, _tmp2)
```

融合 kernel 的逐点写回依赖当前 tile 的坐标，统计量则要等全部 tile 合并完毕。PR 在[剪枝之后][indices]
再次替换索引，避免写回仍引用已删除的父轴。例如剪枝后 `x0` 只剩 `3*x1+x2` 一种展开，store 也要改用这个表达式。
生成归约后处理代码时，[补齐写回需要的广播索引与掩码][alias]。多轴循环在[当前 tile 内写逐点值][stores]，
退出最外层归约循环后再合并并写回统计量。

### Welford 怎样保留归约轴

Welford 为每批样本保存均值 `mean`、相对均值的平方差之和 `m2` 和有效样本数 `weight`。
例如 FP32 输入 `[16, 8, 257]` 执行 `torch.var_mean(x, dim=(0, 2), correction=0)` 应返回 8 组结果，
每组包含 `16 × 257 = 4112` 个有效样本。尾块越界位置应保留原状态，否则填充零也会计入样本数。

**先广播，再按布局合并维度。** 以含两行、两个归约轴的 tile 为例，三维输入 `[2, 1, 1]` 无法直接
广播到二维 `[2, 15]`。PR 让广播判断和发出的 `tl.broadcast_to` 共用 [`broadcast_shape`][layout]。
连续多轴路径需要压平时，先扩展到 `[2, 3, 5]`，再压成 `[2, 15]`。合并后为三份结果
[恢复原轴顺序和单元素维][shape]，便于后续逐行归一化。

**循环归约可以同时处理相邻行。** Ascend 950 上启用 Welford 后，分块循环只对静态且不混入其他归约类型的
`welford_reduce` [选择行向量化轴][axis]。单归约轴还要求沿该轴的访问步长为 1。
最靠近归约维的可用外轴参与分块，[保留行块循环][tiling]。累加器保留各个归约维，
从末维开始[逐轴合并][merge]，每步用 `tl.expand_dims` 恢复轴编号。上述示例的形状变化为
`[2, 3, 5] → [2, 3, 1] → [2, 1, 1]`。

**全归约没有可向量化的外轴。** PR 原版 `8a37a1f1ce` 在检查外轴候选之前就选择了 `SIMD`。
生产代码修正 `a074f6d4e8` [收紧了选型条件][mode]，分块循环仅在存在候选外轴时切换到 `SIMD`。
一次覆盖整个归约范围的 persistent 路径仍可在没有外轴时选择 `SIMD`。

开启 Welford、关闭 persistent，设随机种子为 42，按 `(8192,)`、`(2, 4096)`、`(8191,)` 的顺序
用 `torch.randn(shape) * 0.1` 构造连续 FP32 输入，执行 `torch.var_mean(x, dim=None, correction=0)`。
三组输入在 master 上均为 `simt_template`，
PR 原版均为 `simd`，修订版均恢复为 `simt_template`。三个版本均通过 eager 对照，
修订版方差、均值的最大绝对误差分别为 `9.31e-10`、`1.16e-10`。
[8191 个元素的回归][full] 同时检查循环、`welford_reduce` 和模板类型。

### 合并分块统计量

输入已经是分块统计量时，`welford_combine` 需要合并三个状态。旧的 persistent 分支直接抛出
`RuntimeError: assert False, welford_combine and is not supported now..`。
[新分支][combine] 合并应用掩码后的状态，恢复每个结果的形状和掩码。
[默认算法][helpers] 先求总均值，再根据各块均值与总均值的差修正 `m2`。
关闭 `enable_welford_two_pass` 时采用原有的 `welford_raw`。

**受控回放。** 默认 NPU 策略不拆分 Welford。本次仅针对目标归约长度 R，临时让
`ir.Reduction.num_splits` 在 Welford 阶段返回三路拆分，禁止 no-linear 回退。对 FP32 输入
`torch.randn(16, R) * 0.1`（种子 42）计算 `torch.var_mean(x, dim=-1, correction=0)`。
在 `NPUIndexTritonKernel.reduction` 记录实际进入的分支，并核对生成的合并函数。

R=3072 时，master 进入 persistent 的 `welford_combine` 后抛出上述异常，随后尝试的回退被探针拦截。
PR 头在以下两组输入中均进入该分支，通过 `atol=1e-5, rtol=1e-3` 的 eager 对照。
两组都设置了 `FAST_RUN_WITH_MAX_TILING_NUM=8`。

| R | 生成的合并函数 | 方差最大绝对误差 | 均值最大绝对误差 |
| ---: | --- | ---: | ---: |
| 3072 | `triton_helpers.welford` | 9.31e-10 | 4.66e-10 |
| 3071（含尾部掩码） | `triton_helpers.welford_raw` | 9.31e-10 | 6.98e-10 |

## 带掩码的 cat 如何保护行尾

[历史用例][cat] 沿第 1 维拼接连续 FP16 的 `[7, 410]` 和 `[7, 64]`，左侧为递增正数，右侧全为 `-1`。
历史错误是左侧每行最后 10 个值变成零。例如首行第 400 至 409 列应为 401 至 410，
下标 410 才开始写入 `-1`。

左侧索引为 `410*row + col`，行步长为 410 个元素。FP16 每 16 个元素占 32 字节，`410 % 16 = 10`。
这样的部分行加载在历史 SIMD 模板中有截断风险。Ascend 950 上，[`load()`][load] 在
`SIMD_SIMT_MIX`、无归约轴且加载带临时掩码时，对索引表达式的各个自由符号求导以提取步长。
只要出现大于 1 且未按 32 字节对齐的整数步长，就限制为 `SIMT_ONLY`，从调优候选中排除混合模板。
该规则适用于满足条件的逐点加载。

**当前 master 未复现截断。** 固定 FP16，左右宽度为 410 和 64，逐个运行已编译并参与调优的候选。
每次先把输出填为 `-5`，再与 eager 逐元素核对。master 的 402 个候选和 `a074f6d4e8` 的 100 个候选全部正确。

| 行数 | master 混合模板 | master 纯 SIMT | 修订版混合模板 | 修订版纯 SIMT |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 190 | 140 | 0 | 92 |
| 92 | 36 | 36 | 0 | 8 |

这些数据能确认候选范围缩小和上述输入的正确性。为防止选型回退被数值对照遗漏，
`0adfea9b5d` 在[六个静态用例][cat-test] 中同时检查零容差、`npu_kernel_type` 和 no-linear 标记。
FP16、FP32 的左宽 410、411 均生成 `simt_only`。左宽 416 对两种类型都满足对齐要求，
保留 `simd_simt_mix`。

## 未预加载 MSPTI 时如何选择计时器

Autotune 通过计时选择 kernel 配置。旧逻辑一旦进入批量计时，先调用 [`mspti_batch_benchmark()`][mspti]。
该函数检查 MSPTI 包和 `LD_PRELOAD`，缺少 `libmspti.so` 时抛异常。调用方打印
`mspti batch benchmark failed, switched to profiler batch`，然后尝试 profiler。多批候选会重复触发警告。

PR 在 [`_benchmark_kernel_funcs_batch()`][timing] 中提前检查 `LD_PRELOAD`。
未预加载时直接使用 profiler。已预加载时先尝试 MSPTI，遇到异常或返回数量不符再使用 profiler。
如果 profiler 也失败，函数返回 `None`，由[调用方][caller] 逐个执行 `bench()`。
外层 profiler 会话活跃时仍跳过批量计时。

在未预加载 `libmspti.so` 的设备进程中，以已编译的 FP16 `cat` 为唯一候选，对两个真实计时器统计调用次数。
MSPTI 调用 **0 次**，profiler 调用 **1 次**，返回一个有限正值（约 1.4531 μs）。[四个 mock 用例][timer-test]
还覆盖外层会话启停、未预加载及已预加载但 MSPTI 抛异常的情况。单次计时仅验证路径可用。

## 设备回归中修正的两处测试设置

### LayerNorm 的组轴已经进入向量化循环

PR 原版启动时开启 Welford、关闭 LayerNorm V4，未限制调优候选，26 项中有 24 项通过。
失败的两个用例仍要求 `no_loop_axis=[1]`。对 `(400, 4, 8192)` 和 `(397, 4, 8201)`，
实测 `split_axis=[0, 1]`、`tiling_axis=[1, 2]`、`no_loop_axis=[]`。
`x1` 每次处理一块相邻行，每个行块内分两遍遍历列。下面摘录本轮设备 DSL 的循环头。

```python
        for x1_loop_offset in range(x1_offset, min(x1_offset + X1BLOCK, x1_numel), X1BLOCK_SUB):
            for loop_r2 in range(loops_r2):
```

`a074f6d4e8` 将[四个 LayerNorm 用例][test] 的断言更新为行块循环、`GridNpu`、Welford 调用和 eager 精度。
新增的减均值用例继续覆盖无循环外轴和广播掩码。

### 默认进程缺少 FP16 LayerNorm 分解

`a074f6d4e8` 与 `c3e87d8f2a` 的早期试合并在默认启动时通过 25/27 项。`test_output_and_statistics` 和
`test_contiguous_and_persistent_unchanged` 都报 `torch.float16 != torch.float32`。
单独在 `a074f6d4e8` 上运行这两个用例也能复现。前者将输入转置并整理为 `[24, 80, 8192]`，
后者覆盖连续输入 `[2, 8, 640]` 和 `[2, 8, 6400]`。`aten.native_layer_norm` 返回归一化输出、
均值和标准差倒数，其中统计量的编译结果为 FP16，eager 为 FP32。

后端导入时，[注册函数][register] 先移除已有的 LayerNorm 分解。Welford 默认关闭，专用分解没有注册。
`setUp` 再打开 Welford 已经错过注册时机。此时 [`var_mean_helper_`][dtype] 将 FP32 计算结果转回输入的
FP16 类型。[专用分解][fp32] 在调用 `var_mean` 前就把输入转成 FP32，只有归一化输出转回 FP16。

`0adfea9b5d` 仅调整测试。两个静态 FP16 用例读取 [`select_decomp_table()` 返回的实际分解表][setup]，
保留已有注册。缺失时先断言满足注册条件，再临时补入 `_native_layer_norm_decomposition`。
`ExitStack` 在用例结束后还原表项和配置。两项仍检查 dtype，数值容差保持 `rtol=atol=1e-3`。
[编译辅助函数][native] 将 no-linear 回退设为直接报错，避免后备 kernel 掩盖编译失败。

## 验证范围与复测入口

设备环境为 Ascend 950、Python 3.11.15、PyTorch 2.13.0+cpu、torch_npu 2.13.0.dev20261129、
Triton 3.6.0 和 CANN 9.3.0-beta.1。各版本复用同一 wheel 的 native 组件，隔离加载 234 个编译器
Python 文件，逐文件记录 SHA-256 并核对关键源码。每轮使用独立的 Inductor 和 Triton 缓存。

master 对照实测使用 `c3e87d8f2a`，后续到 `530ca48d9d` 只新增项目布局 YAML。
用 `530ca48d9d` 与 PR 头 `0adfea9b5d` 计算并在设备侧复核的试合并 tree 为
`9e4ebf985597fea931a5f6eb90885a10406faa49`。该 tree 仅用于验证，PR 分支保持原提交。

| 代码与启动条件 | 覆盖范围 | 结果 |
| --- | --- | --- |
| 试合并，两个开关均未设置 | 27 项定向回归和 10 项既有 `var_mean` 回归 | 37 通过，5 项已有 `@skip`，13 项未选中 |
| PR 头，Welford 开、LayerNorm V4 关 | 两项 FP16 统计量、R=5036 的 LayerNorm、六项静态和一项动态 `cat` | 10 通过 |

试合并覆盖了两组 `dim=(0, 2)` 的多轴统计，以及 `[32, 64, 56, 56]` 和 `[16, 256, 56, 56]`
在 Welford 开、关时的训练态 BatchNorm。5 项跳过均来自 `TestVarMean.test_reduction_cases_shapes`
的既有标记。第二轮额外核对了
`[200, 5036]` 的 FP16 LayerNorm，生成 `GridNpu`、`simd`、一处 `welford_reduce` 和两遍 `for loop_r`，
没有 no-linear 重映射。两轮 pytest 均将每组调优配置限制为最多 8 个，结论限于上述设备和用例，
不覆盖全量 CI、整网和性能收益。

在 Ascend/pytorch 仓库根目录运行。每轮先确认实际加载的 `torch_npu._inductor` 来自目标版本。
两个进程使用以下公共设置。

```bash
export PYTHONPATH="$PWD/test:$PWD/test/_inductor${PYTHONPATH:+:$PYTHONPATH}"
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_SPLIT_REDUCTIONS=1
export FAST_RUN_WITH_MAX_TILING_NUM=8
```

试合并使用默认启动设置，测试内部仍按各用例需要临时修改配置。

```bash
unset TORCHINDUCTOR_ENABLE_WELFORD TORCHINDUCTOR_ENABLE_LAYERNORM_V4
python -m pytest -q -rs test/_inductor/test_no_loop_axis_reduction_codegen.py \
  test/_inductor/test_looped_welford_codegen.py test/_inductor/test_var_mean.py \
  test/_inductor/test_dynamic_cat_mask.py test/_inductor/test_autotune_profiler_session.py \
  -k 'NoLoopAxisReductionCodegen or TestNativeWelford or TestVarMean or static_cat_partial_row or batch_benchmark'
```

PR 头在进程启动前设置两个开关。

```bash
export TORCHINDUCTOR_ENABLE_WELFORD=1 TORCHINDUCTOR_ENABLE_LAYERNORM_V4=0
python -m pytest -q -rs test/_inductor/test_looped_welford_codegen.py \
  test/_inductor/test_var_mean.py test/_inductor/test_dynamic_cat_mask.py \
  -k 'output_and_statistics or contiguous_and_persistent or above_persistent or static_cat or dynamic_cat_slice'
```

[pr]: https://gitcode.com/Ascend/pytorch/merge_requests/51443
[issue]: https://gitcode.com/Ascend/pytorch/issues/6767
[ttir]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/scheduling.py#L319
[scheduler]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/npu_combined_scheduling.py#L182
[depth]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/triton.py#L3201
[alias]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/triton.py#L3210
[mask]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/triton.py#L4703
[indices]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/triton.py#L1252
[stores]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/triton.py#L2904
[layout]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/triton.py#L4458
[shape]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/triton.py#L4634
[axis]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/triton.py#L1605
[mode]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/triton.py#L1658
[tiling]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/split_tiling.py#L300
[merge]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/triton.py#L4392
[combine]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/triton.py#L4963
[helpers]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/runtime/triton_helpers.py#L131
[load]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/codegen/triton.py#L5156
[cat]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/test/_inductor/test_dynamic_cat_mask.py#L133
[mspti]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/profiler.py#L146
[timing]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/runtime/triton_heuristics.py#L1556
[caller]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/runtime/triton_heuristics.py#L1763
[test]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/test/_inductor/test_no_loop_axis_reduction_codegen.py#L58
[native]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/test/_inductor/test_looped_welford_codegen.py#L86
[timer-test]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/test/_inductor/test_autotune_profiler_session.py#L102
[plain]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/test/_inductor/test_no_loop_axis_reduction_codegen.py#L80
[full]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/test/_inductor/test_looped_welford_codegen.py#L127
[register]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/decomposition.py#L368
[fp32]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/decomposition.py#L56
[dtype]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/torch_npu/_inductor/lowering.py#L678
[setup]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/test/_inductor/test_looped_welford_codegen.py#L60
[cat-test]: https://gitcode.com/luqichao/pytorch_new/blob/0adfea9b5de4b72a3332648cba4a1997b69e5f0f/test/_inductor/test_dynamic_cat_mask.py#L146
