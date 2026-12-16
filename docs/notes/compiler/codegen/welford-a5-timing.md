---
title: A5 宽 Welford 归约的候选计时和运行时分块选择
---

# A5 宽 Welford 归约的候选计时和运行时分块选择

[A5 Welford 七项优化][study] · 第 4 项 · [提交 a7ffb5c00e][commit]

**作用是改善宽归约的运行时分块选择。** 调优器交错运行候选，用每个候选五次计时的中位数排序，
降低单次异常延迟对选择的影响。
同一份编译结果可以用不同的运行时 `BLOCK` 启动，
即使后端中间表示完全一致，分给各个程序的行数也可能不同。

## 从同一份编译产物看分块差异

早期 A5 定向对照 `ev_ab_a_test` 与 `ev_ab_ev_a` 使用物理 0 上的
`modelA_bs18_18x64x1024`。两次选中的 `.ttadapter` 文件 SHA-256 相同，
均为 `ca5d5f574af672d3e1692e82d14ba8c6bebb65330d3c574858f0719455b13ed0`，
其中有 `tensor<2x4096xf32>`。`kernel_details.csv` 中的 `Block Num` 却从 36 变为 56。

| 计时实验 | Block Num | Inductor 每次耗时 | eager 每次耗时 | eager / Inductor |
| --- | ---: | ---: | ---: | ---: |
| 原路径 | 36 | 43.028 µs | 32.841 µs | 76.32% |
| 交错计时 | 56 | 30.411 µs | 32.890 µs | 108.15% |

每种模式各统计 10 次完整 forward，Inductor 平均耗时下降约 29.3%。
这里观测到的是运行时分核和性能同时变化，单凭 `Block Num` 无法还原所有启动参数。

七项合入后的全量验收中，modelA 仍启动 56 个程序，但[整除候选][divisors]让片上形状从
2×4096 变为 2×8192。Inductor 为 21.244 µs，eager 为 34.804 µs，比值为 163.83%。
要单独观察计时方法的影响，应看上表中编译结果相同的两行。

## 计时在什么时候生效

早期实验 `ev_a` 在向量化、非持久化 Welford 路径上检查行轴是否分核以及归约长度。
[提交中的配置生成][wide]将适用范围收紧，用 `_is_wide_welford` 检查以下条件。

- Ascend 950，SIMD 类型，未启用分组或 combo 子核，没有要求禁用线性块重映射的标志。
- 各轴静态值与传入长度一致且为正，行轴参与分核。仅有一到两个归约轴，均可分块且不参与分核。
- 归约长度乘积大于 4096 且不超过 16384。只知道动态形状的估计值时不进入该路径。

通过后设置 `wide_welford`。调优器保留原有的编译变体去重、试跑、缓存与
[候选初筛][plan]。例如两个候选使用同一 launcher、运行时行块不同，仍分别构造调用。
只有已入选、需要实际计时的配置才会进入[批量计时入口][batch]。

在 `aggresive_autotune` 关闭、未要求带宽 profiling、外层没有活动的 NPU profiler 时，
调优器使用交错计时。其他情况走既有逻辑。这样避免调优期间再次打开用户的性能采集会话。

## 相邻事件如何计算中位数

[`_benchmark_welford_events`][event] 在当前流上将每个候选排入队列，共 5 轮。
设有 A、B 两个候选，记录顺序如下。

```text
E0 A E1 B E2 A E3 B E4 A E5 B E6 A E7 B E8 A E9 B E10
```

末尾只等待一次 `E10`。A 的五个值来自 `E0→E1`、`E2→E3`、…、`E8→E9`，
B 使用另外五段。每个候选取中位数，单位保持毫秒。
共有 k 个候选时记录 `5k + 1` 个事件、执行 `5k` 次候选调用。
单次启动延迟对中位数影响较小，连续的主机提交间隙、同卡竞争仍可能改变排名。

若任一中位数为零、负数或非有限值，函数返回 `None`。
若记录过程抛出 `RuntimeError`，入口记录警告后回退。两者都允许沿用逐个候选的 `bench`。

## 证据边界与回归方法

同组对照还有三例，单位为 µs。保留了采样不完整和明显异常的记录。

| 行数 | 原路径 Inductor / eager | 交错计时 Inductor / eager | 解释 |
| ---: | ---: | ---: | --- |
| 5184 | 107.548 / 104.315 | 105.482 / 104.249 | 差距小，不能据此声称稳定提速 |
| 4854 | 82.422 / 63.405 | 81.758 / 80.207 | 前者 eager 只有 8 次，不能量化收益 |
| 1216 | 6013.752 / 24.382 | 22.741 / 24.451 | 前者单核最小 23.676、最大 11953.936，存在极端波动 |

[回归测试][test] 用模拟时间检查执行顺序、单位、一次离群延迟及零值回退，
还验证已有 profiler 活跃时不会调用该计时器。
设备上要另用[验收脚本][study]检查 `op_statistic.csv`、`kernel_details.csv` 和实际选中的编译产物。
Event 仅用于选择配置。上述设备耗时不包含编译和调优的时间，不能据此推断冷启动耗时。

[commit]: https://gitcode.com/luqichao/pytorch_new/commit/a7ffb5c00e7f80e4cf1724b2cacd5ea460a515ef
[divisors]: welford-a5-divisors.md
[wide]: https://gitcode.com/luqichao/pytorch_new/blob/a7ffb5c00e/torch_npu/_inductor/runtime/triton_heuristics.py#L4208
[batch]: https://gitcode.com/luqichao/pytorch_new/blob/a7ffb5c00e/torch_npu/_inductor/runtime/triton_heuristics.py#L1557
[event]: https://gitcode.com/luqichao/pytorch_new/blob/a7ffb5c00e/torch_npu/_inductor/runtime/triton_heuristics.py#L4389
[plan]: https://gitcode.com/luqichao/pytorch_new/blob/a7ffb5c00e/torch_npu/_inductor/runtime/triton_heuristics.py#L1646
[test]: https://gitcode.com/luqichao/pytorch_new/blob/a7ffb5c00e/test/_inductor/test_welford_autotune.py#L13
[study]: welford-a5-95.md
