---
title: A5 上合并连续维以融合 QCV3 的 Welford 后处理
---

# A5 上合并连续维以融合 QCV3 的 Welford 后处理

[A5 Welford 七项优化][study] · 第 3 项 · [提交 d29ce64069][commit]

**作用是把两层 LayerNorm 之间的逐点计算并入第一层。** 仅靠[直接重排循环][view]仍难以融合这个用例。
第一层 LayerNorm 后有一段逐点计算，按后续视图拆成了四维。
先让 Inductor 合并确实连续的循环，再尝试对齐第一层的三维计算范围，
可以消去一次单独处理 335,544,320 个元素的 kernel 调用。
前六项合入后，整个 forward 从三个核减到两个，设备耗时由 6967.262 降至 4570.569 µs。
其中还包含调优和分块变化，34.4% 的降幅只能作为组合效果。

## 从模型表达式找出两层之间的边界

用例 `qcv3_dual_reduction_512x80x640` 保留了历史名称。
[实际 forward][fwd] 的两次归约长度均已放大到 8192。
第一层对加法结果做归约，第二层读入以下视图。

```python
    transposed = ln1_out.view(512, 1024, 80, 8).permute(0, 2, 1, 3).reshape(512, 80, 8192)
```

第一层每行有 8192 列，调度器记录的外层和归约范围为 `((512, 80), (8192,))`。
基线消费者 `op4` 的范围为 `((512, 1024, 80, 8), 1)`。
两者的元素数相同，但把 1024 直接按 80 拆开会跨越原来的维度边界。
[NPU 后端的兼容性检查][compatible] 使用 `_split_iteration_ranges` 尝试拆分，
遇到 `CantSplit` 就返回 False。

合并循环前，必须依据实际的读写下标判断连续性。例如两个相邻维的范围为 1024 和 80，
若所有相关访问都能用 `80 × i + j` 表示，可以先视为 81920 个位置，再拆为 80 和 1024。
若某个访问依赖单独的 `i` 或 `j` 而不允许合并，则由[原生合并逻辑][merge]保留边界。
这一步不会用元素总数相等来承诺所有转置都能融合。

## 重试流程与撤销范围

[后端重试函数][retry] 继承静态、同设备、直接读取 Welford 输出和普通逐点消费者等限制。

1. 先保存消费者的循环快照。原范围与目标兼容时，直接重排。
2. 不兼容时先通知外层 `_before_loop_state_mutation()`，再执行 `merge_loops()`。
   如果循环维数没有减少，立即拒绝这次尝试。
3. 在目标范围上重建索引并规范化依赖。再次检查后端兼容性，交给原始垂直融合规则判定。
4. 局部检查失败时恢复[即时快照][snapshot]。垂直融合检查通过后，后端仍可能拒绝整个融合，
   此时由外层 [`_LoopMutationTracker`][tracker] 负责恢复。

第二步的通知很重要。在本次使用的 PyTorch 2.13 中，
[`apply_loop_reindexing`][apply] 会主动通知监听器，[`merge_loops`][scheduler] 直接写入循环体和范围。
如果首次通知发生在合并之后，外层回滚只能恢复合并过的状态。
[回归测试][test] 模拟了即时拒绝和通过后再拒绝两种时序，逐项比较原始循环快照。

## 生成代码还保留了什么

在 `focus1` 的 `ir_post_fusion.txt` 中可读到以下两行。

```text
op0_op1_op3_op4.unmet_dependencies = []
op4.group.iteration = ((512, 80, 8192), 1)
```

第一层和 `op4` 已在同一组。`output_code.py` 仍然分两个 kernel 调用。

```python
            triton_red_fused_add_clone_native_layer_norm_pe_0.run(arg2_1, arg0_1, arg1_1, arg3_1, arg4_1, buf0, buf3, buf4, 512, 80, 8192, stream=raw_stream0)
            triton_red_fused__unsafe_view_add_clone_native__1.run(buf4, arg5_1, arg6_1, buf8, 512, 80, 1024, 8, stream=raw_stream0)
```

`buf4` 仍然要落到内存。第二层对它的读取偏移为
`655360 × d0 + 8 × d1 + 640 × (d2 // 8) + d2 % 8`。
例如 `d0 = d1 = 0` 时，列 7 读位置 7，列 8 读位置 640。
因此第一层后处理可以融合，第二层仍有跨步访问。

## 性能与正确性

下表根据 `op_statistic.csv` 统计设备耗时，单位为 µs。第一行中间一列为单独的逐点核。
各列独立四舍五入，合计使用原始总时间除以 10。

| 批次 | 第一层归约及已融合计算 | 独立逐点核 | 第二层 | Inductor 合计 | eager | 比值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线 | 906.703 | 3038.434 | 3022.125 | 6967.262 | 5799.990 | 83.25% |
| focus1 | 1533.500 | 已并入第一层 | 3037.070 | 4570.569 | 5841.787 | 127.81% |
| 七项合入后全量 | 1523.960 | 已并入第一层 | 3031.928 | 4555.888 | 6050.253 | 132.80% |

第一层及其后处理由约 3945 µs 降至 1534 µs，第二层仍约为 3 ms，主要差异集中在第一层。
全量验收沿用了 `focus1` 第一层的编译结果。第二层的片上形状从 16×64×8 变为 8×128×8，
耗时相差约 5 µs。两轮都只需启动两个核。

按[验收说明][study]选取上述用例，依次检查范围、`buf4` 的读写和两个核的设备时间。
该函数返回第二层结果和第一层的均值、标准差倒数，三者相对 eager 的最大绝对误差分别为
0.03125、2.3652e-5、1.3769e-5。只验证最终输出会漏掉第一层暴露的两个统计量。

[commit]: https://gitcode.com/luqichao/pytorch_new/commit/d29ce64069543edd842b402363297c5d70eb5056
[view]: welford-a5-view.md
[fwd]: https://github.com/limbochao/torch-learn/blob/2795a0c5/scripts/tests/welford/test_welford_norm_perf_npu.py#L678
[compatible]: https://gitcode.com/luqichao/pytorch_new/blob/d29ce64069/torch_npu/_inductor/codegen/triton.py#L1243
[retry]: https://gitcode.com/luqichao/pytorch_new/blob/d29ce64069/torch_npu/_inductor/choices.py#L99
[test]: https://gitcode.com/luqichao/pytorch_new/blob/d29ce64069/test/_inductor/test_looped_welford_codegen.py#L47
[merge]: https://github.com/pytorch/pytorch/blob/cf30153c4c13/torch/_inductor/loop_body.py#L212
[snapshot]: https://github.com/pytorch/pytorch/blob/cf30153c4c13/torch/_inductor/scheduler.py#L3913
[tracker]: https://github.com/pytorch/pytorch/blob/cf30153c4c13/torch/_inductor/scheduler.py#L3964
[apply]: https://github.com/pytorch/pytorch/blob/cf30153c4c13/torch/_inductor/scheduler.py#L2321
[scheduler]: https://github.com/pytorch/pytorch/blob/cf30153c4c13/torch/_inductor/scheduler.py#L2372
[study]: welford-a5-95.md
