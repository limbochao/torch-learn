---
title: MobileViT-S 动态 shape 推理精度异常定界
---

# MobileViT-S 动态 shape 推理精度异常定界

**在本文记录的 Ascend950PR_9579 环境中，9 个问题 kernel 在 CPU 解释器里均与 eager 逐元素一致，
在设备上直接编译执行均可复现精度异常。** 其中 K13、K31、K35、K54、K56 在本次整模中实际超差。
K17、K19、K37、K50 在本次整模选块下通过，单独指定下表中的候选分块后也会超差。
另一套环境使用同型号设备，K13 的整模分块通过。仅凭设备型号和 Triton Ascend 版本无法判断能否复现。

问题定界到 **Triton Ascend 的设备编译或执行路径**。绕过 Inductor 直接调用 `triton.compile` 即可复现。
尚未定位到具体编译 pass 或设备指令，未修改生产代码。

## 解释器如何核验

9 个独立脚本都用两种输入运行，一种是这次整模中该 kernel 收到的实际输入，另一种是固定随机种子 1337 的输入。
每次将输出初始化为 NaN，独立计算 PyTorch eager 参考值。**18 次解释器运行的最大绝对误差均为 0，
对应的 18 次 A5 直接执行均超差。** 另外复核 199 个设备超差配置，使用各自的扫描输入，
同版解释器的最大绝对误差也均为 0。这些配置覆盖同一批 9 个 kernel。多缓冲开关计入设备配置数。

核验时在导入 Triton 前设置 `TRITON_INTERPRET=1`，并做了三项检查。

1. 检查 `@triton.jit` 返回的对象类型为 `triton.runtime.interpreter.InterpretedFunction`。
2. 记录 `GridExecutor.__call__` 的实际调用。18 次均各进入一次，所有输入和输出张量都在 CPU。
3. 让 `triton.compile` 一旦被调用就报错。18 次均未触发，核验进程也未导入 `torch_npu`。

在该版本的 `triton/runtime/jit.py` 中，`jit` 根据 `knobs.runtime.interpret` 选择解释器。
`triton/runtime/interpreter.py` 中的 `InterpretedFunction.run` 直接调用 `GridExecutor` 执行 Triton 函数。
`multibuffer` 是设备编译选项，用于让相邻循环迭代轮换使用片上缓冲区。
解释器不模拟该调度，因而本次结论限于上述函数、输入和分块的计算语义。

## 9 个 kernel 的独立复现结果

点击表中的 kernel 编号可直接打开对应的独立脚本。
下表的设备结果来自实际输入快照，按 `torch.isclose(输出, eager参考, rtol=0.001, atol=0.001)` 统计。
子块依次表示样本、2 × 2 小块内的行和列、空间位置、通道。第二维对应 `T1BLOCK_SUB`。
最后一列是同一份输入在解释器中的最大绝对误差。

| Kernel | 配置来源 | 子块 | multibuffer | A5 超差数 | A5 最大绝对误差 | 解释器 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| [K13][k13] | 整模 | 1 × 2 × 2 × 40 × 64 | 开 | 1,143,022 / 1,179,648 | 0.907726 | 0 |
| [K31][k31] | 整模 | 1 × 2 × 2 × 5 × 192 | 开 | 172,384 / 393,216 | 0.584668 | 0 |
| [K35][k35] | 整模 | 1 × 2 × 2 × 5 × 192 | 关 | 183,615 / 393,216 | 1.261139 | 0 |
| [K54][k54] | 整模 | 1 × 2 × 2 × 3 × 128 | 关 | 38,112 / 122,880 | 1.156707 | 0 |
| [K56][k56] | 整模 | 1 × 2 × 2 × 3 × 64 | 关 | 38,399 / 122,880 | 403.4002 | 0 |
| [K17][k17] | 候选 | 1 × 2 × 2 × 8 × 144 | 关 | 523,278 / 1,179,648 | 1.534657 | 0 |
| [K19][k19] | 候选 | 1 × 2 × 2 × 8 × 144 | 关 | 524,268 / 1,179,648 | 173.3690 | 0 |
| [K37][k37] | 候选 | 1 × 2 × 2 × 5 × 192 | 关 | 184,317 / 393,216 | 173.0390 | 0 |
| [K50][k50] | 候选 | 1 × 2 × 2 × 3 × 128 | 关 | 35,264 / 122,880 | 0.464689 | 0 |

## K13 的两种分块

[k13.py][k13] 默认保留整模分块。下表使用脚本内置的随机输入，种子为 1337。
两个分块的启动块均为 `(1, 2, 40)`，区别在于空间和通道维度的子块大小以及多缓冲设置。

| 运行方式 | 子块 | multibuffer | 本次 A5 超差数 | 最大绝对误差 |
| --- | --- | --- | ---: | ---: |
| `python k13.py` | 40 × 64 | 开 | 1,162,385 | 18.538498 |
| `python ../k13_multibuffer.py` 的关闭组 | 40 × 64 | 关 | 0 | 1.90735e-6 |
| `python k13.py --case mask` | 8 × 144 | 关 | 518,584 | 10.467602 |

**40 × 64 分块的异常表现为重复读取第 0 通道。** 输入是连续 NCHW 张量 `[8, 144, 32, 32]`，
stride 为 `[147456, 1024, 32, 1]`。将特征图填成从 1 开始的连续整数，固定归一化参数后，
前三个通道应为 `[1, 1025, 2049]`，A5 读成了 `[1, 1, 1]`。
只关闭该分块的 `multibuffer` 后，地址测试的 1,179,648 个输出值全部正确。

**8 × 144 候选分块单独触发掩码异常。** 使用相同的连续整数输入，
通道 128 应读到 131073，设备返回 0。开关多缓冲时均有 524,288 个有效位置读成零。
这组结果不能用来判断 40 × 64 分块是否复现了通道读取错误。

### K13 整模分块的跨环境对照

两套环境均以空缓存运行 `python k13.py`，目标为 `Ascend950PR_9579`。
两边使用 torch `2.13.0+cpu`、torch_npu `2.13.0.dev20261230`、triton `3.6.0`。
缓存元数据均为 `multibuffer=True`、`num_stages=2`、`compile_mode=simd_simt_template`。

| 环境 | triton_ascend | 超差数 | 最大绝对误差 | `.npubin` SHA-256 前 12 位 |
| --- | --- | ---: | ---: | --- |
| A5，CANN 9.2.0 | `3.6.0+dev20261229` | 1,162,385 | 18.538498 | `3ff7f53bbc91` |
| 同一张 A5 卡，CANN 9.2.0 | `3.6.0.post4` | 1,162,385 | 18.538498 | `a6ba71003ba7` |
| Debian 容器的实测输出 | `3.6.0.post4` | 0 | 1.90735e-6 | `2d6437f5352e` |

在 A5 的独立目录加载 `3.6.0.post4` 后，9 个脚本用固定随机输入得到的超差数和最大误差均与日包一致，
解释器均为 `bad=0`、`max_abs=0`。K13 用真实输入快照运行仍有 1,143,022 个元素超差。
两版包在 A5 上加载 CANN 9.3.0-beta.1 复测 K13，随机输入也均有 1,162,385 个元素超差。

**同一张卡上换包没有改变 K13 的精度结果。** CANN 9.2.0 下，两版包内置的 BiShengIR 分别为
`2.0.0 7c580e0d1ffe` 和 `2.1.0 6c2959ec8514`。它们收到的 `.ttadapter` 和生成的 LLVM IR 均逐字节一致。
最终设备二进制 `.npubin` 只有 7 个字节不同，全部位于 `.comment` 段的构建时间，存放设备指令的 `.text` 段相同。
因此，整文件哈希不同不足以证明两套环境执行了不同的指令。Debian 容器通过的具体原因仍待核对。

在本文的 A5 上，直接运行、使用空缓存重编译以及设置 `TRITON_DISABLE_FFTS=1` 后重编译，整模分块都超差。
后两次得到的 `.npubin` 完全相同。该版 Triton 的 `backends/ascend/utils.py` 中，
`force_disable_ffts` 对该变量发出弃用警告，实际根据目标架构决定是否禁用 FFTS。

在相同环境下对比 40 × 64 分块的多缓冲开关，两次交给 BiShengIR 的输入文件 `.ttadapter` 逐字节一致。
除输入输出路径外，编译命令仅 `--enable-auto-multi-buffer=True/False` 不同。
分别用这两条命令重编译，产物均与各自实际执行的设备二进制逐字节一致。

如需对照编译结果，可在 `kernels` 目录用单独的缓存运行默认配置。

```bash
d=$(mktemp -d)
ASCEND_RT_VISIBLE_DEVICES=0 TRITON_CACHE_DIR="$d" python k13.py
sha256sum "$d"/*/*lay_13.ttadapter "$d"/*/*lay_13.npubin
python - "$d"/*/*lay_13.npubin <<'PY'
import hashlib
import sys
from elftools.elf.elffile import ELFFile

with open(sys.argv[1], "rb") as f:
    code = ELFFile(f).get_section_by_name(".text").data()
    print(".text", hashlib.sha256(code).hexdigest())
PY
```

下表给出两版包在 A5、CANN 9.2.0 下共同的 SHA-256。

| 比较对象 | SHA-256 |
| --- | --- |
| `.ttadapter` | `a6e445e86ea80df4b0f0c540e24ba80d51b123242252b609e57dd7f3fe8d17c4` |
| `.npubin` 的 `.text` 段 | `0d642a5cf0b1d2f014e9e2f66c793c1f52bea2dc2a5bdf8b0aad1e48fe07cda5` |

## 掩码问题的定界

**掩码异常在关闭多缓冲时仍可触发。** 掩码决定 `tl.load` 哪些位置可以读取。
对本次整模的 K31、K35、K54、K56，令 `i = 子块内空间行号 × 子块通道数 + 子块内通道号`。
在参考计算中只把 `i % 256 >= 128` 处的特征图读取置零，就能在 2.39e-7 的最大绝对误差内重建设备输出。
K31 单独关闭多缓冲仍超差。199 个失败配置中有 99 对仅多缓冲开关不同，开关两侧均可复现。

在 `patch_mask.py` 中，使用 8 × 144 子块、关闭多缓冲，删去归一化，仅保留一次读取和一次写出。
147,456 个有效元素中有 65,536 个读成零，输出中没有残留的哨兵值。
首错位置 `[0, 0, 128]` 应为 131073，设备返回 0。解释器用精确相等检查通过。

## 整模复现与前向定位

2026-12-30 在 Ascend950PR_9579 的 `pta_213_cicd` 环境复测。
整模与上表中的直接执行使用物理 0 卡。设备有并发负载，期间出现过非临界温度告警。
自动调优可能选中其他分块，复查时可用下方脚本固定配置。

| 组件 | 版本 |
| --- | --- |
| TorchBench 与 torch_npu 提交 | Ascend/pytorch master `7d6ac3a74046` |
| torch_npu | `2.13.0.dev20261230`，日包构建 `20261230.3` |
| triton_ascend | `3.6.0+dev20261229`，BiShengIR 2.0.0 `7c580e0d1ffe` |
| 运行环境 | CANN 9.2.0，Python 3.11.15，torch 2.13.0+cpu，timm 1.0.30 |

在 `benchmarks/torchbench` 目录运行以下命令。

```bash
python timm_models.py --accuracy --inference --float32 --backend inductor --npu-backend triton \
  --disable-aclgraph --only mobilevit_s --iterations 2 --dynamic-shapes --accu-summary
```

通过 `timm_main` 记录编译图、选块和精度比较的输出。两次输入均为 `[8, 3, 256, 256]`。
捕获一张图，0 个 graph break。结果为 **`fail_accuracy`**，7,982 / 8,000 个输出超差，
最大绝对误差 13.98584，平均绝对误差 6.3867031。

固定 65 个 kernel 的实际选块回放，与整模编译结果逐元素相同。沿前向逐次检查 105 次调用的 117 个输出，
用每次调用自己的输入计算参考值，排除上游误差传播。首错在 K13，另有 K31、K35、K54、K56 独立超差。
只关闭 K13 的多缓冲，并把这四个 kernel 的 `T1BLOCK_SUB` 从 2 改为 1，
受控回放的超差数降至 0 / 8,000，最大绝对误差 0.000549316。这组改动仅用于定界。

## 独立复现

每个脚本都包含完整的 Triton 函数、失败配置、随机输入和 eager 参考计算。
只下载一个文件就能运行对应的 kernel，无需生成脚本、模型权重或输入快照。
函数语法树、编译签名和对齐属性均已与整模生成代码逐项核对。

以 K35 为例，在加载 CANN 和测试环境后，从 [kernels 目录][kernels] 运行以下命令。
设备模式使用逻辑设备 0。示例指定物理 0 卡，运行前请核对占用。

```bash
TRITON_INTERPRET=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 python k35.py
ASCEND_RT_VISIBLE_DEVICES=0 python k35.py
```

在同一目录中依次运行全部 9 个用例。

```bash
for kernel in k*.py; do
    TRITON_INTERPRET=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 python "$kernel"
    ASCEND_RT_VISIBLE_DEVICES=0 python "$kernel"
done
```

脚本默认使用种子 1337 的随机输入，超差数会与整模输入快照的结果不同。
例如 K35 在 A5 上有 181,378 / 393,216 个元素超差。解释器输出为 `mode=interpreter`、`bad=0`、`max_abs=0.0`。
K13 默认运行整模分块，`--case mask` 只运行候选分块。两种分块的解释器结果都与 eager 逐元素一致。
如有单次调用的 `(before, after)` 快照，可用 `--snapshot` 传入，参考值从输入独立计算。

另有 3 个定界脚本位于[上一级目录][repro]。`python k13_multibuffer.py --address` 检查通道地址，
`python k31_mask.py` 使用 5 × 64 候选子块检查掩码错误，
`python patch_mask.py` 运行纯重排最小用例。

[repro]: https://github.com/limbochao/torch-learn/tree/main/scripts/repro/cicd/mobilevit_s_dynamic_20261228
[kernels]: https://github.com/limbochao/torch-learn/tree/main/scripts/repro/cicd/mobilevit_s_dynamic_20261228/kernels
[k13]: https://github.com/limbochao/torch-learn/blob/main/scripts/repro/cicd/mobilevit_s_dynamic_20261228/kernels/k13.py
[k31]: https://github.com/limbochao/torch-learn/blob/main/scripts/repro/cicd/mobilevit_s_dynamic_20261228/kernels/k31.py
[k35]: https://github.com/limbochao/torch-learn/blob/main/scripts/repro/cicd/mobilevit_s_dynamic_20261228/kernels/k35.py
[k54]: https://github.com/limbochao/torch-learn/blob/main/scripts/repro/cicd/mobilevit_s_dynamic_20261228/kernels/k54.py
[k56]: https://github.com/limbochao/torch-learn/blob/main/scripts/repro/cicd/mobilevit_s_dynamic_20261228/kernels/k56.py
[k17]: https://github.com/limbochao/torch-learn/blob/main/scripts/repro/cicd/mobilevit_s_dynamic_20261228/kernels/k17.py
[k19]: https://github.com/limbochao/torch-learn/blob/main/scripts/repro/cicd/mobilevit_s_dynamic_20261228/kernels/k19.py
[k37]: https://github.com/limbochao/torch-learn/blob/main/scripts/repro/cicd/mobilevit_s_dynamic_20261228/kernels/k37.py
[k50]: https://github.com/limbochao/torch-learn/blob/main/scripts/repro/cicd/mobilevit_s_dynamic_20261228/kernels/k50.py
