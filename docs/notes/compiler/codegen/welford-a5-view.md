---
title: A5 上把 GroupNorm 的逐点计算并入 Welford 归约
---

# A5 上把 GroupNorm 的逐点计算并入 Welford 归约

[A5 Welford 七项优化][study] · 第 2 项 · [提交 5ea0f2514d][commit]

**作用是消除 GroupNorm 中独立的逐点核。** 第一次垂直融合检查失败时，尝试用归约的循环范围表达消费者。
垂直融合指把写出数据的生产者和读取这些数据的消费者放进同一个 kernel。
这里生产者计算分组统计量，消费者对输入做标准化、乘权重并加偏置。

在 `groupnorm_large` 上，重排后每次 forward 从两个核合为一个。
Inductor 耗时从 7.545 降至 4.506 µs，下降约 40.3%，相当于同轮 eager 性能的约 128.3%。
另一个用例 `groupnorm` 也合成了一个核，但此时仍低于目标，需要继续优化分块。

## 同一组统计量为什么匹配不上

[普通 GroupNorm 用例][case] 输入为 `[16, 128, 24, 24]`，分为 8 组。
每个样本每组有 16 个通道、576 个空间位置，共归约 9216 个值。
生产者的外层循环为 `(16, 8)`，归约循环为 `(16, 576)`。
统计量只需要 `16 × 8 = 128` 个存储位置。

基线的 `ir_post_fusion.txt` 中，`op0` 写入与 `op3` 读取同一个缓冲区的表达式如下。

```text
op0.writes = [MemoryDep('buf0', c0, {c0: 128})]
    [   MemoryDep('buf0', 8*c0 + ((c1//16)), {c0: 16, c1: 128}),
op3.group.iteration = ((16, 128, 24, 24), 1)
```

读取表达式中的 `c0` 是样本、`c1` 是通道。以样本 2、通道 35 为例，
第 2 组内的第 3 个通道读取统计量 `8 × 2 + 35 // 16 = 18`。
若把消费者循环改写成 `(样本, 组, 组内通道, 空间位置)`，
同一读取只依赖前两维，规范化后可与写入的线性下标匹配。
新循环仍遍历全部 1,179,648 个元素。

`focus1` 中同一份 IR 的对应字段如下，所有外部统计量依赖已在融合组内满足。

```text
op0_op1_op3.unmet_dependencies = []
op3.unmet_dependencies = [MemoryDep('buf0', c0, {c0: 128}), MemoryDep('buf1', c0, {c0: 128})]
op3.group.iteration = ((16, 8, 16, 576), 1)
```

## 调度器如何限制改写

1. [垂直融合入口][entry] 优先调用原始 `Scheduler.can_fuse_vertical`。首次拒绝后，
   只在 Ascend 950 且 Welford 已开启时检查输出组标记。生产者和消费者必须在同一 NPU 上，
   消费者必须直接读取该生产者的输出，生产者中带标记的节点属于同一组。
2. [重建循环的函数][retry] 只处理单个 `SchedulerNode` 包装的 `ComputedBuffer`，
   其计算必须为普通 `Pointwise`，排除 `Scatter`。所有归约节点的循环范围必须一致。
   消费者不能带归约维，原范围与目标范围不同，轴长全为静态正整数，两个范围的元素总数相同。
3. 令目标范围为生产者的外层维加归约维。先保存循环状态，再调用
   [`apply_loop_reindexing`][apply]。它通过[展平和重新拆分线性下标][body]调用原计算，
   并更新调度分组。随后规范化读写依赖，再交给[原始垂直融合检查][vertical]判断。
   写入覆盖和其他中间依赖仍可阻止融合。
4. 在 `finally` 中检查是否获准融合，失败或异常时还原快照。
   后续[连续维合并][fold]又补上了原范围难以直接拆分时的兼容性检查。

这里的“相同元素数”只能说明可以重建循环。最终能否复用统计量还取决于重建后的实际依赖。

## 性能拆解

下表是完整 forward 的设备耗时，单位为 µs，每格按 **Inductor / 同轮 eager** 排列。
基线、两批定向实验和全量验收各自保留同轮的 eager 对照。
对照早期 `fr2` 代码，[最终入口][entry]增加了 Welford 开关和 Ascend 950 两项检查。
本次 A5 测试满足这两个条件。

| 输入 | 基线 | 视图重排 `fr2_run` | 前六项 `focus1` | 七项合入后全量 |
| --- | ---: | ---: | ---: | ---: |
| 16×128×24×24 | 11.575 / 6.848 | 9.497 / 6.767 | 5.896 / 6.733 | 6.136 / 7.027 |
| 8×256×16×16 | 7.545 / 6.135 | 4.506 / 5.780 | 4.837 / 5.881 | 4.804 / 6.441 |

基线第一例的归约和逐点核各为 6.723、4.852 µs，第二例为 4.025、3.520 µs。
视图重排后两例都只剩 `triton_red_fused_native_group_norm_0`，每 10 次 forward 调用 10 次。
第一例此时仍慢于 eager，后续[整除分块][tiles]提供了完整覆盖 `(16, 576)` 的配置。
第二例在视图重排阶段已经通过。七项合入后，两个用例依然各用一个核，
同轮 eager / Inductor 分别为 114.52% 和 134.09%。

## 如何验证

在[验收环境与脚本][study]上分别选择 `test_TC_GN_PERF_001_groupnorm_perf` 和
`test_TC_GN_PERF_002_groupnorm_large_reduction_perf`。检查 IR 中 `op3` 的循环域分别为
`(16, 8, 16, 576)` 和 `(8, 8, 32, 256)`，再核对 profiler 中独立逐点核是否消失。
同输入精度对照中，两例相对 eager 最大绝对误差均为 1.1921e-7。
验证拒绝路径时可运行 `TestWelfordViewFusion`，检查循环体、分组和依赖均还原。

[commit]: https://gitcode.com/luqichao/pytorch_new/commit/5ea0f2514d16f3a346d152316f20175eae4b67a8
[entry]: https://gitcode.com/luqichao/pytorch_new/blob/5ea0f2514d/torch_npu/_inductor/choices.py#L120
[retry]: https://gitcode.com/luqichao/pytorch_new/blob/5ea0f2514d/torch_npu/_inductor/choices.py#L67
[apply]: https://github.com/pytorch/pytorch/blob/cf30153c4c13/torch/_inductor/scheduler.py#L2321
[body]: https://github.com/pytorch/pytorch/blob/cf30153c4c13/torch/_inductor/loop_body.py#L303
[vertical]: https://github.com/pytorch/pytorch/blob/cf30153c4c13/torch/_inductor/scheduler.py#L7678
[case]: https://github.com/limbochao/torch-learn/blob/2795a0c5/scripts/tests/welford/test_welford_norm_perf_npu.py#L513
[fold]: welford-a5-fold.md
[tiles]: welford-a5-divisors.md
[study]: welford-a5-95.md
