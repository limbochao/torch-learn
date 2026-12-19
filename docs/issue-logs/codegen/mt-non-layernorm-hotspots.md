---
title: MT 中 LayerNorm 以外的热点分析与复现
---

# MT 中 LayerNorm 以外的热点分析与复现

本记录汇总原始 MT trace 中 LayerNorm backward 之外的主要耗时，并记录新增独立复现脚本在 NPU_A5 的验证结果。完整的 LayerNorm backward 根因分析见[对应记录](hstu-layernorm-backward-v210-analysis.html)。

## 结论

按优化目标区分后，LayerNorm 之外有三项值得跟进：

1. **转置 clone + sum 是优先级最高的 Inductor 单核候选。** Inductor trace 中的 red_fused__unsafe_view_clone_sum_transpose_view_0 占 3.890 ms/step，每步 16 次，MTE2=0、Vec=0.993。已有 [permute-clone-sum 复现](../../../scripts/repro/permute_clone_sum_backward_repro.py)覆盖对应反向子图。需要将完整子图的 Eager/Inductor 差值一并核算，单核耗时不能直接视作净退化。
2. **稀疏 Jagged 索引与聚合是绝对耗时较大的端到端路径，Inductor 净退化较小。** 原始 trace 中选定的 JaggedUniqueIndices、Unique2、相关 Sort/ScatterElements 和 IndexAdd 算子合计 Eager 16.829 ms/step、Inductor 17.450 ms/step，净差 +0.621 ms/step。主要成本在大规模 Unique/Sort、Jagged 索引映射和长度为 15,808,200 的 IndexAdd。绝对耗时高，但这些主要是 Eager 和 Inductor 共用的原生算子。
3. **BF16→FP32 Cast 是确认的 Inductor 回退，绝对影响有限。** 原始 trace 中形状为 279936 的 Cast 每步 17 次，Eager 0.283 ms/step，Inductor 0.832 ms/step，净差 +0.548 ms/step，约占整网 +37.038 ms/step 回退的 1.5%。

HSTU projection/SiLU 的共享重计算和融合边界已由[单块 HSTU 用例](../../../scripts/repro/hstu_layernorm_backward/hstu_block_inductor_repro.py)覆盖，不再另建重复脚本。

## 原始 MT Trace 证据

口径为 data/MT/eager/kernel_details.csv 和 data/MT/inductor/kernel_details.csv 的 Step Id=10..14，对选定 kernel 的 Duration(us) 求和后除以 5。稀疏合计只纳入下表所列的索引、Unique/Sort 和 IndexAdd 类 kernel，不代表整条稀疏分支或整网耗时。

| 热点 | Eager (ms/step) | Inductor (ms/step) | 净差 (ms/step) | 调用与结构 |
| --- | ---: | ---: | ---: | --- |
| BF16→FP32 Cast，输入 [279936] | 0.283 | 0.832 | +0.548 | 17 次/step |
| Jagged 索引映射 | 2.628 | 3.467 | +0.840 | 包含 LinearizeIndex、Length、DelinearizeUniqueIndex |
| Unique2、关联排序和 scatter | 6.287 | 6.294 | +0.007 | 主 Unique2 Sort 单次约 4.60 ms，另含 Cumsum、AdjacentDifference、UniqueConsecutive 和 ScatterElements |
| IndexAdd | 7.913 | 7.688 | -0.225 | 每步 1 个大 IndexAdd，索引长 15,808,200，更新宽度 16；另有较小 Unique 输出聚合 |
| 选定稀疏索引、Unique/Sort、IndexAdd kernel 合计 | 16.829 | 17.450 | +0.621 | 汇总口径见上文 |
| red_fused__unsafe_view_clone_sum_transpose_view_0 | 未按对应 Eager 算子名匹配 | 3.890 | 待端到端核算 | 16 次/step，MTE2=0、Vec=0.993 |

原始 Inductor trace 的 17 次 Cast 合计 0.832 ms/step。其中一些 Cast 还可能被其他图或 layout 路径复用，当前复现将它们作为独立、同形状操作重复 17 次，便于剥离 Cast 路径。原始 MT 的稀疏索引每个 step 会因有效 unique 数变化而产生不同输出行数，因此 IndexAdd 输出 shape 也会变化。

## 新增复现用例

新增脚本位于 [scripts/repro/mt_non_layernorm_hotspots_repro.py](../../../scripts/repro/mt_non_layernorm_hotspots_repro.py)，入口见 [repro README](../../../scripts/repro/README.md)。脚本提供两个复现路径。

- cast：对 17 个独立的 [279936] BF16 张量做 BF16→FP32，比较 Eager 和 Inductor，并逐项校验输出。
- sparse：合成 ID 输入执行 unique(sorted=True, return_inverse=True)，再按 inverse ID 以 int32 目标索引执行 embedding-style index_add_。对照 Eager 和 Inductor，并输出主要 device kernel 耗时。
- 稀疏 shape 默认缩小。MT 尺度运行参数为 --sparse-rows 15808200 --sparse-vocab 193359 --embedding-dim 16。FP32 updates 本身约占 0.94 GiB，加上 ID、Unique 临时量和输出还需要额外设备内存。

从 torch-learn 仓库根目录启动 NPU profiling。

~~~bash
./scripts/repro/hstu_layernorm_backward/run_npu_perf.sh \
  scripts/repro/mt_non_layernorm_hotspots_repro.py \
  --device npu --case all \
  --sparse-rows 15808200 --sparse-vocab 193359 --embedding-dim 16 \
  --warmup 5 --repeat 10 \
  --profile-dir /tmp/mt_nonlayernorm/profile \
  --summary-json /tmp/mt_nonlayernorm/result.json
~~~

稀疏复现不包含原始 MT 的 263 段 Jagged linearization/length/delinearization 算子，也不复刻真实数据分布和每步变化的 unique 输出长度。它用于单独观察 Unique 与 IndexAdd 在目标长度和词表规模下的 A5 原生路径，不用于声称完整稀疏分支收益。

## NPU_A5 验证

测试环境为 Ascend950PR_9579、物理卡 2、Torch 2.13.0+cpu、torch_npu 2.13.0+git38817dc、Triton-Ascend 3.6.0、CANN 9.2.0。原始 trace 使用 torch_npu 2.10 系列，因此下表用于验证新增复现路径和方向，不能与原始 trace 直接做跨版本性能对比。

全尺寸配置使用 Cast 17 次/step、15,808,200 个 ID、词表 193,359、宽度 16，warmup 5 次、repeat 10 次。Eager/Inductor 输出以 `rtol=1e-3, atol=1e-3` 校验，两种执行方式均通过。

| 复现项 | Eager (μs/step) | Inductor (μs/step) | 主要 kernel |
| --- | ---: | ---: | --- |
| Cast 17 次 | 44.96 | 35.59 | Eager aclnnInplaceCopy_Cast 17 次；Inductor triton_poi_fused__to_copy_0 17 次 |
| 合成稀疏 Unique + IndexAdd | 9,914.79 | 9,442.02 | Sort 约 4,590 μs、Unique Scatter 约 2,500 μs；Inductor 将 int32 转换、IndexAdd 和零初始化融合为约 1,344 μs 的 Triton kernel |

这次 A5 复现显示合成稀疏子图的总耗时仍主要由两种执行模式共同调用的 Sort/Unique 原生算子决定。Inductor 在该合成路径略快，不能据此抵消原始 MT 中实测的稀疏组 +0.621 ms/step 差值。

## 复现与优化优先级

1. 先用既有 permute_clone_sum_backward_repro.py 测量 clone + sum 子图的完整 Eager/Inductor 前向、反向差值，并查看 Inductor 3.890 ms kernel 对应的输出与访存结构。
2. 如果目标是减少完整 MT 的壁钟耗时，进一步还原 Jagged Unique 的 263 段输入与长度变化，再分别看 LinearizeIndex、Unique2 和大 IndexAdd 的 Eager/Inductor 端到端差值。
3. Cast 已明确有 Inductor 回退，可单独作为低风险 codegen 候选，但整网净影响约 0.548 ms/step，优先级低于 LN 和 3.890 ms 的 clone + sum 候选。

这些优先级来自 trace 中的暴露耗时，不是优化收益承诺。当前没有对上述热点做优化后端到端 A/B。
