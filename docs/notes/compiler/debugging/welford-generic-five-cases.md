---
title: Welford 五类归约的通用优化分析
published: false
---

# Welford 五类归约的通用优化分析

分析日期：2026-12-03。目标是 `eager_us / inductor_us >= 0.95`，即 `inductor_us <= eager_us / 0.95`。
原性能脚本的 `inductor <= eager * 1.05` 略严格，对应 95.238%。本文保留原始时间，另算 95% 目标。
仅考虑通用 Inductor/codegen、Triton-Ascend、NPUIR 优化；不新增手写算子或 template。

## 数据与源码

- 用户提供的 `Final/A5` 与 `Final/L20` 是离线基线；A5 使用 PR50830 分支，但数据未附精确提交号。
  不把离线生成物自动归属到当前 PR head。
- 本次从 [PR50830](https://gitcode.com/Ascend/pytorch/pull/50830) 的
  `48d81c5666cf2da2c4c9af5dd0bb129f42e4e0b6` 创建 `perf/welford-pr50830-generic`，已推送 origin。
- 原用例为 [test_welford_norm_ori.py](../../../../scripts/tests/welford/test_welford_norm_ori.py)，
  确切输入与 forward 直接复用；新实验入口为
  [run_welford_generic_study.py](../../../../scripts/tests/welford/run_welford_generic_study.py)。
- 新实验使用 NPU_A5 容器、`pta_213_case`，对当前提交的 compiler Python 文件建立进程专用 overlay。
  底层 native wheel 共用，未重编译。Python 3.11.15、torch 2.13.0+cpu、
  torch_npu 2.13.0.dev20261129、Triton 3.6.0。
- 归档只收最终结果与分析；原始 profiler、DSL/IR、缓存留在 `<workspace>/tmp/welford/`。

## Final 基线

[可下载结果表](../../../../artifacts/welford-generic-five-cases/final-baseline.csv)。单位 µs。
设备时间为每种 OP 的 `Total Time(us)` 之和除以 10 次有效 forward。

| 用例 | A5 eager | A5 Inductor | 性能比 | 95% 对应耗时上限 | Inductor 需降低耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| groupnorm | 7.133 | 12.175 | 58.59% | 7.508 | 38.33% |
| groupnorm_large | 6.029 | 7.667 | 78.65% | 6.346 | 17.23% |
| instancenorm | 16.080 | 20.794 | 77.33% | 16.926 | 18.60% |
| full_reduction | 2.368 | 3.010 | 78.67% | 2.493 | 17.19% |
| tail_block | 375.037 | 495.057 | 75.76% | 394.776 | 20.26% |

CSV 汇总时间已四舍五入，因此重算比值可能与原表末位有差异。
L20 五项分别达到 eager 的 148.61%、268.14%、181.06%、226.18%、158.91%；
只能说明该端编译路径有收益，不能把两种硬件的绝对耗时或 eager 实现直接横比。

## 逐项生成代码证据

M 表示独立统计组数，R 表示每组归约长度。tile 表示一次处理的数据块，mask 表示屏蔽无效元素。
例如 R=6400、R tile=256 需要 25 轮；tile=8192 可一轮完成，但必须屏蔽 1792 个无效元素。

### GroupNorm 两项：统计与输出之间存在 kernel 边界

`groupnorm` 输入 `(16,128,24,24)`，8 groups，M=128、R=9216。
`groupnorm_large` 输入 `(8,256,16,16)`，8 groups，M=64、R=8192。
eager 均为一个 `GroupNormSilu` kernel，名字不意味着本用例启用了 SiLU。
Inductor 为 `triton_red_fused_native_group_norm_0` 和 `triton_poi_fused_native_group_norm_1`。
前者分别占 6.9954 / 3.9503 µs，后者占 5.1794 / 3.7163 µs。

`Final/A5` 的 `model__4`、`model__5` 中，统计 kernel 写 mean/M2，pointwise 再读取统计量、原输入和 affine。
`ir_pre_fusion.txt` 中统计迭代域为 `((16,8),(16,576))`，输出为 `((16,128,24,24),1)`；
输出统计量索引含 `channel // 16`。这提示应检查 view 前后迭代域对齐与融合兼容性。
现阶段不能把全部差距归为 launch，也不能声称融合会将主输入读取次数减半。

### InstanceNorm：单 kernel 的分块与归约成本

输入 `(8,64,80,80)`，M=512、R=6400。
eager 的 `BatchNormV3` 为 10.4379 µs，4 次 Fill 合计 5.6418 µs。
Inductor 已融合为单个 kernel，20.7943 µs；减少 kernel 数量本身未带来优势。
DSL 中统计与归一化分别有一个 R 循环，输入有两处 `tl.load`。

当前 PR 的 `runtime/triton_heuristics.py` 在存在 bounded 候选时只保留
R tile 128..4096、行 tile 1..16、且整除每个 R 轴的组合。
R=6400 的二次幂整除候选最大为 256，可能排除更少循环的大 tile。
这是候选空间限制的源码事实；实际收益需固定生成策略、记录获胜 tile 后验证。

### 全归约：小任务的 kernel 内开销

输入 `(2,4096)`，M=1、R=8192，只读 32 KiB 并输出两个 FP32 标量。
eager 为一个 ReduceVar，2.3675 µs；Inductor 为一个归约 kernel，3.0102 µs。
`ir.py::num_splits` 对 Welford 禁止分割，生成程序在一个 program 内循环归约。
并行拆分会增加合并 kernel；小 R 是否受益必须实测，不能直接照搬大归约的 split 策略。

### 尾块：非整除 mask、统计状态与非对齐行访问

输入 `(2,4096,8191)`，M=8192、R=8191，FP32，`10000 + randn`。
eager LayerNormV4 为 375.0374 µs，Inductor 单 kernel 为 495.0570 µs。
DSL 的统计循环维护逐 lane mean/M2/count，随后读取输入做 affine；尾部元素需要 mask。
8191 的行 stride 也不同于 8192，不能把差距全部归为最后一个无效元素。

本次 PR 已有中心矩合并和部分 rsqrt 外提，不重复列为待实现收益。
候选包括静态有效计数、减少循环状态、满 R tile 与行 tile 联合搜索，以及低层非对齐访存。
任何候选必须保留大均值、小方差的稳定性。全量输出需与同输入 eager 和分块 CPU FP64 参考比较。

## 验证进度

已完成离线数据与 DSL 核对；当前提交的同卡基线、候选实验和准确性验证进行中。
尚未声明任何新增优化达到 95%。最终记录应区分源码修改、实验策略与未验证的底层候选。
