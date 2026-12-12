---
published: false
---

快照生成时间：2026-12-03 14:39:07+08。源码按2026-12-03 11:55+08锁定，版本hash见正文。
card6两版主75项均完成：master34性能PASS/41性能FAIL，perf42PASS/33性能FAIL，75对采样有效。
4个fullgraph均成功编译/执行；master2性能PASS/2性能FAIL，perf全部性能PASS。
代表准确性仍为partial：master固定10项含tail已通过，已知qcvdual/热点2192集成FAIL；其余结果仍在回收。
同卡原case/default-autotune复测由11项扩为12项，使用v3队列；未执行共同fixed-config优化实验。
本文件是当前分析快照，部分章节保留较早快照的结构证据；进展以接力状态文件为准。

`<task>/...`明确表示项目外证据，不是仓库内文件链接；全量JSON、日志、trace、生成代码/IR均留在项目外。
`<master-run>`/`<perf-run>`对应本文源码pin下card6正式run；`<diagnostic-run-card2>`仅为旧环境诊断。
源码别名M/P分别指`<task>/master-pr50830/torch_npu/_inductor`与
`<task>/perf-welford-dev/torch_npu/_inductor`；生成物N/M数字指相应正式run的case序号。
I/J获胜IR别名分别位于`<task>/evidence/runs/<perf-run>/triton_cache`与
`<task>/evidence/runs/<master-run>/triton_cache`，必要获胜hash按正文保留。
这些引用只标证据身份；尚未隔离验证的优化候选不记为已实现收益。

# perf/welford-dev 物理卡 6 完整 75 项 PMU 与实际配置

本报告更新到 2026-12-03 T0502 本地完整证据，正式 perf6 主采样已完成 75/75 个 eager/compiled 配对。
新 master+PR `c8e136c96e2de5c7ce798f6fd169178552d9040e` 的物理卡6测试正在进行，尚无完整同卡对照，不能据此给出两分支结论。
旧卡1/2只作为诊断，旧 `61c7518` 精度结果是中间版本，不代表 fresh master；这里没有复用旧卡时间或配置。

数据目录：`<task>/evidence/runs/<perf-run>`。源 SHA `aae6b0753df1070c5d5ec432ca533ba3322bfbab`，
见 environment.json（外部证据：`<task>/evidence/runs/<perf-run>/environment.json`）、source_manifest.json（外部证据：`<task>/evidence/runs/<perf-run>/source_manifest.json`）。
实际物理卡6，`ASCEND_RT_VISIBLE_DEVICES=6`，逻辑卡0，可见1卡，设备 `Ascend950PR_9579`；
`<case-env>`：Python3.11.15、torch2.13.0+cpu、torch_npu2.13.0.dev20261129、Triton3.6.0，
Welford=True、LayerNorm_v4=False。底座 torch SHA `cf30153c4c131c8164ee7798e5022d810682e2cb`，
torch_npu SHA `1bfa5ec5192db1548e6fab6ac323fafaeebabc64`。environment未记录物理核心数；
下面 PMU Block Num 和从 tiling 算出的 grid 描述 launch program 数，不能直接作为物理核心数或实际占用。

已本地运行：

```bash
python3 -B summarize_pmu.py <task>/evidence/runs/<perf-run> --output pmu-perf6-complete75.json
python3 -B build_perf6_snapshot.py
```

PMU JSON（外部证据：`<task>/pmu-perf6-complete75.json`）、完整75项状态（外部证据：`<task>/perf6-state-complete75.json`）、
全部生成配置（外部证据：`<task>/perf6-configs-complete75.json`）、非kernel runtime任务（外部证据：`<task>/pmu-perf6-runtime-complete75.json`）。
这些命名固定完整75范围；first14/41/58文件仍保留各自历史快照范围，不混入最终结果。

150 profiles=75完整配对；75条call唯一且顺序严格对应collected。
317条op_statistic Count均为正10整数倍，与5090条kernel_details逐OP Count/Total精确相等；
全部5090个kernel按(device,stream,task)匹配task_time，每条Duration差为0，无重复key。
300条PLACE_HOLDER_SQE排除。JSON errors及OP issues为空；每个OP的26个PMU字段样本数均与Count一致，
共有8242个字段分布。PMU字段原始缺失不会补0；union MatMul的AIC字段确有非零，其他向量kernel的AIC零来自原始CSV。

非占位task_time共5230条，比kernel多140条合法runtime任务：

| eager profile | 额外 task | 总 task_time us |
| --- | --- | ---: |
| zj_djw_ln256_256 | 10 MEMCPY_ASYNC + 10 DAVID_EVENT_RECORD | 29.2730 |
| zj_djw_ln256_u3_368x256 | 20 MEMCPY_ASYNC + 20 DAVID_EVENT_RECORD | 57.0660 |
| zj_djw_multi2ln_512_512 | 20 MEMCPY_ASYNC + 20 DAVID_EVENT_RECORD | 63.4980 |
| zj_v306_ln512_512 | 10 MEMCPY_ASYNC + 10 DAVID_EVENT_RECORD | 28.9750 |
| zj_v306_ln64_64 | 10 MEMCPY_ASYNC + 10 DAVID_EVENT_RECORD | 29.0200 |

这些任务名称N/A，没有对应op_statistic kernel，不能加入标准设备耗时，也不标SAMPLING_ERROR。
正确匹配范围是5090个kernel全部匹配；额外runtime任务单列，不能说所有非占位task与kernel一一对应。

标准forward设备时间=所有OP的Total Time(us)/10，排除编译/host时间。
PMU AIV/Vec/Scalar/MTE2/MTE3是每次OP调用的字段均值，管线可重叠，不能相加成总时间；
Wait Time单独记录，不能加到Duration。重复Add/LayerNorm/Fill按Count与Total/10处理，不能只拿Avg。
状态42 PASS、33 PERFORMANCE_FAIL，无compile/runtime/sampling error，没有缺失时间。
completion记录performance_rows=75、completed_75_performance_rows=True、worker_exit_code=1；
退出1与33项性能阈值失败一致，不能归为编译失败。PASS只指compiled≤eager×1.05，不是精度结论。
原脚本4项fullgraph（DJW multi2ln64_1、multi2ln64_64、multi4ln32_32、multi4ln64_64）均已实际编译和测完且PASS。

两项 OP Type 粗 Max/Min≥10，按既定门槛保留outlier_flag/needs_retest=True、原始有效均值和排名；
粗聚合可以包含不同shape及kernel，必须先分组再判断是否真长尾：

| case / eager OP | Count | Min us | Max us | Avg us | Max/Min | 分组判断 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| zj_v306_multi3ln_64_61x64x64 / LayerNormV4 | 30 | 85.651 | 6183.283 | 735.950 | 72.191603 | 3种LN shape，各组仍有真长尾 |
| zj_djw_multi3ln_64_6505 / Add | 80 | 3.680 | 682.444 | 125.922 | 185.446739 | 6种Add shape聚合，各组1.011–1.386，无同shape长尾证据 |

分组证据见 perf6-duration-groups.json（外部证据：`<task>/perf6-duration-groups.json`），以(Name,InputShapes,InputDtypes,Block Num)分组。

| case | InputShapes | Count | Min us | Max us | Avg us | 组内Max/Min |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| zj_v306_multi3ln_64_61x64x64 | 61,64,8192;1;8192;8192 | 10 | 128.109 | 2429.835 | 375.2472 | 18.966934 |
| zj_v306_multi3ln_64_61x64x64 | 61,300,8192;1;8192;8192 | 10 | 573.644 | 6183.283 | 1151.1584 | 10.778955 |
| zj_v306_multi3ln_64_61x64x64 | 61,56,8192;1;8192;8192 | 10 | 85.651 | 5663.489 | 681.4471 | 66.122859 |
| zj_djw_multi3ln_64_6505 | 8192;753664 | 30 | 6.038 | 8.369 | 7.4728 | 1.386055 |
| zj_djw_multi3ln_64_6505 | 48234496;753664 | 10 | 163.407 | 167.155 | 165.2692 | 1.022937 |
| zj_djw_multi3ln_64_6505 | 226099200;753664 | 10 | 674.909 | 682.444 | 677.8616 | 1.011164 |
| zj_djw_multi3ln_64_6505 | 42205184;753664 | 10 | 128.370 | 132.153 | 129.9965 | 1.029470 |
| zj_djw_multi3ln_64_6505 | 6505;598460 | 10 | 7.433 | 8.538 | 7.8722 | 1.148661 |
| zj_djw_multi3ln_64_6505 | 598460;598460 | 10 | 3.680 | 4.560 | 3.9585 | 1.239130 |

v306三个LN组各10次，组内比18.967/10.779/66.123，不能把其本轮PASS解释为稳定收益；值得在同输入同卡复测。
DJW6505 Add粗185.447来自任务规模差异，不能称随机停顿或采样异常；真实整体增量609.4918 us仍值得针对性复测，
不是用粗flag删除均值或排名。cvr_stack61 eager LN粗比5.2695未达10，未标flag也不能单凭这一点保证跨任务稳定。

全部75项本轮同eager状态如下：

| case | eager us | compiled us | 增量 us | 相对 eager | 状态 | 粗门槛需复测 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| layernorm | 374.0788 | 386.4533 | 12.3745 | +3.31% | PASS | False |
| layernorm_large | 373.5254 | 389.5872 | 16.0618 | +4.30% | PASS | False |
| batchnorm | 10.1320 | 5.0232 | -5.1088 | -50.42% | PASS | False |
| batchnorm_large | 13.0818 | 10.3587 | -2.7231 | -20.82% | PASS | False |
| groupnorm | 7.4128 | 7.0659 | -0.3469 | -4.68% | PASS | False |
| groupnorm_large | 6.0250 | 4.8894 | -1.1356 | -18.85% | PASS | False |
| instancenorm | 16.3735 | 8.7605 | -7.6130 | -46.50% | PASS | False |
| instancenorm_large | 14.2091 | 5.1770 | -9.0321 | -63.57% | PASS | False |
| full_reduction | 2.9132 | 3.2288 | 0.3156 | +10.83% | PERFORMANCE_FAIL | False |
| tail_block | 375.3753 | 465.3963 | 90.0210 | +23.98% | PERFORMANCE_FAIL | False |
| modelA_286x64x1024 | 1654.8795 | 1119.1397 | -535.7398 | -32.37% | PASS | False |
| modelA_bs18_18x64x1024 | 32.8561 | 47.5670 | 14.7109 | +44.77% | PERFORMANCE_FAIL | False |
| modelA_bs36_36x64x1024 | 183.1598 | 101.6313 | -81.5285 | -44.51% | PASS | False |
| modelA_bs72_72x64x1024 | 415.9907 | 209.5844 | -206.4063 | -49.62% | PASS | False |
| modelA_bs143_143x64x1024 | 832.7769 | 542.9406 | -289.8363 | -34.80% | PASS | False |
| modelE1_381x80x640 | 1887.9101 | 1612.3172 | -275.5929 | -14.60% | PASS | False |
| modelE1_bs24_24x80x640 | 89.5737 | 95.8785 | 6.3048 | +7.04% | PERFORMANCE_FAIL | False |
| modelE1_bs48_48x80x640 | 240.9391 | 217.0226 | -23.9165 | -9.93% | PASS | False |
| modelE1_bs96_96x80x640 | 479.0061 | 474.0363 | -4.9698 | -1.04% | PASS | False |
| modelE1_bs190_190x80x640 | 949.7013 | 918.4485 | -31.2528 | -3.29% | PASS | False |
| qcv3_dual_reduction_512x80x640 | 6947.4086 | 8400.4605 | 1453.0519 | +20.92% | PERFORMANCE_FAIL | False |
| qcv3_hotspot_17000x512 | 790.9944 | 833.1638 | 42.1694 | +5.33% | PERFORMANCE_FAIL | False |
| qcv3_hotspot_2192x512 | 82.1465 | 105.3303 | 23.1838 | +28.22% | PERFORMANCE_FAIL | False |
| welford_286x64x1024 | 832.3828 | 1193.2013 | 360.8185 | +43.35% | PERFORMANCE_FAIL | False |
| cvr_stack_61x40x1536 | 123.5355 | 60.9493 | -62.5862 | -50.66% | PASS | False |
| cvr_stack_54x40x1536 | 33.8308 | 35.9254 | 2.0946 | +6.19% | PERFORMANCE_FAIL | False |
| cvr_stack_92x40x1536 | 54.8341 | 81.6060 | 26.7719 | +48.82% | PERFORMANCE_FAIL | False |
| cvr_add_permute_61x16x1024 | 42.2350 | 32.8651 | -9.3699 | -22.19% | PASS | False |
| cvr_add_permute_61x8x1024 | 27.4633 | 20.6800 | -6.7833 | -24.70% | PASS | False |
| cvr_add_permute_54x16x1024 | 39.0942 | 23.2212 | -15.8730 | -40.60% | PASS | False |
| cvr_add_permute_54x8x1024 | 26.0856 | 13.3444 | -12.7412 | -48.84% | PASS | False |
| cvr_add_permute_92x16x1024 | 57.1662 | 63.9541 | 6.7879 | +11.87% | PERFORMANCE_FAIL | False |
| cvr_add_permute_92x8x1024 | 35.7000 | 42.9830 | 7.2830 | +20.40% | PERFORMANCE_FAIL | False |
| union_ln_mm_23x768 | 14.6962 | 13.3272 | -1.3690 | -9.32% | PASS | False |
| union_residual_ln1_23x1x768 | 11.6984 | 6.7599 | -4.9385 | -42.22% | PASS | False |
| union_residual_ln1_115x1x768 | 15.7225 | 10.0594 | -5.6631 | -36.02% | PASS | False |
| union_residual_ln2_23x1x768 | 17.6187 | 6.3834 | -11.2353 | -63.77% | PASS | False |
| union_residual_ln2_115x1x768 | 25.0078 | 9.8707 | -15.1371 | -60.53% | PASS | False |
| zj_v306_ln256_744x256 | 16.7643 | 20.7126 | 3.9483 | +23.55% | PERFORMANCE_FAIL | False |
| zj_v306_ln512_2461x512 | 45.0838 | 62.3069 | 17.2231 | +38.20% | PERFORMANCE_FAIL | False |
| zj_v306_multi2ln_64_2461x8x64 | 910.5160 | 1282.9093 | 372.3933 | +40.90% | PERFORMANCE_FAIL | False |
| zj_v306_multi2ln_64_5856x1x64 | 280.9338 | 307.8197 | 26.8859 | +9.57% | PERFORMANCE_FAIL | False |
| zj_v306_ln512_512 | 530.7646 | 118.4454 | -412.3192 | -77.68% | PASS | False |
| zj_v306_multi2ln_32_744x8x32 | 285.5268 | 435.1792 | 149.6524 | +52.41% | PERFORMANCE_FAIL | False |
| zj_v306_ln64_5856x64 | 132.2300 | 149.3245 | 17.0945 | +12.93% | PERFORMANCE_FAIL | False |
| zj_v306_ln64_64 | 1446.5744 | 301.5338 | -1145.0406 | -79.16% | PASS | False |
| zj_v306_multi3ln_64_61x64x64 | 2207.8527 | 743.0645 | -1464.7882 | -66.34% | PASS | True |
| zj_v306_multi2ln_64_61x64 | 11.4006 | 9.4202 | -1.9804 | -17.37% | PASS | False |
| zj_v316fr_ln256_1216x256 | 24.2335 | 32.8968 | 8.6633 | +35.75% | PERFORMANCE_FAIL | False |
| zj_v316fr_multi2ln_64_5184x1x64 | 248.1559 | 460.0662 | 211.9103 | +85.39% | PERFORMANCE_FAIL | False |
| zj_v316fr_multi2ln_32_1216x8x32 | 467.3653 | 565.5128 | 98.1475 | +21.00% | PERFORMANCE_FAIL | False |
| zj_v316fr_ln512_4854x512 | 82.3104 | 119.2612 | 36.9508 | +44.89% | PERFORMANCE_FAIL | False |
| zj_v316fr_ln64_5184x64 | 99.1558 | 123.9523 | 24.7965 | +25.01% | PERFORMANCE_FAIL | False |
| zj_v316fr_multi2ln_64_4854x8x64 | 1794.7403 | 2268.9011 | 474.1608 | +26.42% | PERFORMANCE_FAIL | False |
| zj_v316fr_multi3ln_64_54x64x64 | 535.1226 | 634.2094 | 99.0868 | +18.52% | PERFORMANCE_FAIL | False |
| zj_v316fr_multi3ln_64_54x64 | 18.0092 | 12.5700 | -5.4392 | -30.20% | PASS | False |
| zj_djw_multi2ln_32_32 | 155.4228 | 204.2261 | 48.8033 | +31.40% | PERFORMANCE_FAIL | False |
| zj_djw_multi2ln_64_1 | 90.8329 | 80.9533 | -9.8796 | -10.88% | PASS | False |
| zj_djw_multi2ln_64_1_1 | 61.5119 | 60.7535 | -0.7584 | -1.23% | PASS | False |
| zj_djw_multi3ln_64_6505 | 1890.6237 | 2500.1155 | 609.4918 | +32.24% | PERFORMANCE_FAIL | True |
| zj_djw_multi2ln_64_64 | 94.6736 | 92.0740 | -2.5996 | -2.75% | PASS | False |
| zj_djw_ln256_256 | 81.2421 | 22.6975 | -58.5446 | -72.06% | PASS | False |
| zj_djw_ln256_u3_368x256 | 51.4538 | 16.3766 | -35.0772 | -68.17% | PASS | False |
| zj_djw_multi5ln_32_32 | 256.3384 | 301.2463 | 44.9079 | +17.52% | PERFORMANCE_FAIL | False |
| zj_djw_ln512_u0_92x512 | 6.6526 | 6.6558 | 0.0032 | +0.05% | PASS | False |
| zj_djw_ln64_u24_368x64 | 11.1875 | 13.0983 | 1.9108 | +17.08% | PERFORMANCE_FAIL | False |
| zj_djw_ln256_u3_368x256_1 | 11.1770 | 13.0810 | 1.9040 | +17.03% | PERFORMANCE_FAIL | False |
| zj_djw_multi3ln_64_64 | 63.8656 | 26.0129 | -37.8527 | -59.27% | PASS | False |
| zj_djw_multi3ln_32_32 | 52.6639 | 63.4418 | 10.7779 | +20.47% | PERFORMANCE_FAIL | False |
| zj_djw_multi2ln_512_512 | 123.6723 | 35.5904 | -88.0819 | -71.22% | PASS | False |
| zj_djw_multi4ln_32_32 | 198.5811 | 204.4469 | 5.8658 | +2.95% | PASS | False |
| zj_djw_multi4ln_64_64 | 69.7643 | 59.3379 | -10.4264 | -14.95% | PASS | False |
| zj_djw_multi2ln_512_u0_92x512 | 17.5445 | 19.3985 | 1.8540 | +10.57% | PERFORMANCE_FAIL | False |
| zj_djw_multi3ln_64_64_1 | 39.1736 | 19.5375 | -19.6361 | -50.13% | PASS | False |
| zj_djw_multi4ln_64_1 | 231.7697 | 247.2236 | 15.4539 | +6.67% | PERFORMANCE_FAIL | False |

优化排查先按同轮eager的绝对设备时间增量排序，而不是只看百分比；粗flag均值仍按原方法纳入：

| 优先级 | case | 增量 us | 相对 eager |
| ---: | --- | ---: | ---: |
| 1 | qcv3_dual_reduction_512x80x640 | 1453.0519 | +20.92% |
| 2 | zj_djw_multi3ln_64_6505 | 609.4918 | +32.24% |
| 3 | zj_v316fr_multi2ln_64_4854x8x64 | 474.1608 | +26.42% |
| 4 | zj_v306_multi2ln_64_2461x8x64 | 372.3933 | +40.90% |
| 5 | welford_286x64x1024 | 360.8185 | +43.35% |
| 6 | zj_v316fr_multi2ln_64_5184x1x64 | 211.9103 | +85.39% |
| 7 | zj_v306_multi2ln_32_744x8x32 | 149.6524 | +52.41% |
| 8 | zj_v316fr_multi3ln_64_54x64x64 | 99.0868 | +18.52% |
| 9 | zj_v316fr_multi2ln_32_1216x8x32 | 98.1475 | +21.00% |
| 10 | tail_block | 90.0210 | +23.98% |
| 11 | zj_djw_multi2ln_32_32 | 48.8033 | +31.40% |
| 12 | zj_djw_multi5ln_32_32 | 44.9079 | +17.52% |
| 13 | qcv3_hotspot_17000x512 | 42.1694 | +5.33% |
| 14 | zj_v316fr_ln512_4854x512 | 36.9508 | +44.89% |
| 15 | zj_v306_multi2ln_64_5856x1x64 | 26.8859 | +9.57% |

qcv、DJW6505、多个双LN和Welford286的增量远大于full reduction的0.3156 us，应优先核这些路径。
下面分类定位可观测整体任务；混合kernel的Duration不能虚构成独立阶段时间：

| 类别 | 本次可观测整体任务与边界 |
| --- | --- |
| 归约 | qcv red0含add+LN1统计，整体1410.2217 us；full两kernel整体1.8697/1.3591 us |
| 归一化仿射 | Welford286及双LN的red同时包含统计和输出；qcv red2整体3481.3103 us；DJW6505 red1含add+统计+输出2068.0622 us |
| 重排 | qcv poi1融合归一化仿射、add和布局访问，整体3508.9285 us；eager有Transpose，不能直接逐阶段抵减 |
| 其他 | union MatMul、eager Add/Fill及DJW fullgraph辅助kernel；runtime memcpy/event单列且排除标准耗时 |

配置JSON覆盖全部75项，共135个生成kernel，全部在active compiled PMU中存在；127个收集到的best_config，
其余8个固定/简化kernel保留null及DSL固定参数。74项有output_code.py trace；第67项M66的本地trace目录未收集到，
但run.log:18460（外部证据：`<task>/evidence/runs/<perf-run>/run.log:18460`）起至18656保存完整输出源码，18658记录trace生成，性能及PMU完整。
已原文提取至model66_output_code.py（外部证据：`<task>/recovered-perf6/model66_output_code.py`），JSON单列provenance；缺trace文件不是compile或采样错误。
AOT ID和trace model编号可能不同（M66源码AOT65），按run.log用例/trace与collected顺序绑定，不按AOT编号猜测。

两个cache目录有多个best：yd的E1bs190/Y4与qcv red2/Y16、lf的full与cvr_add61x8；
绑定核block符号和实际grid，不按目录取第一个。SequentialComboKernelGrid配置无split_axis/split_blocks，
保留suffix block和NPU_SUBKERNEL参数、grid_from_config=null，实际PMU grid单列，不能填造普通grid。
best参数与DSL固定constexpr分别保留；例如DJW6505 red1 best Xsub304，DSL固定Xsub300，不能直接把304当实际执行tile。

代表配置如下；其余及每个kernel的精确参数见JSON。BLOCK描述program外层范围，BLOCK_SUB描述一轮向量tile。

| model/tag | kernel | 实际BLOCK参数 | mode / multibuffer / warps | PMU grid | DSL |
| --- | --- | --- | --- | ---: | --- |
| M0 layernorm | red0 | Y0BLOCK=1；X1BLOCK=152；Y0BLOCK_SUB=1；X1BLOCK_SUB=2；R2BLOCK_SUB=4096 | simd_simt_template/True/1 | 56 | M0:84（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__0_inference_0.0/output_code.py:84`） |
| M1 layernorm_large | red0 | Y0BLOCK=1；X1BLOCK=152；Y0BLOCK_SUB=1；X1BLOCK_SUB=2；R2BLOCK_SUB=4096 | simd_simt_template/True/1 | 54 | M1:84（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__1_inference_1.1/output_code.py:84`） |
| M2 batchnorm | red0 | X0BLOCK=2；R2BLOCK_SUB=32；R1BLOCK_SUB=256 | simd_simt_template/True/1 | 32 | M2:93（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__2_inference_2.2/output_code.py:93`） |
| M3 batchnorm_large | red0 | X0BLOCK=5；R2BLOCK_SUB=16；R1BLOCK_SUB=576 | simd_simt_template/True/1 | 52 | M3:93（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__3_inference_3.3/output_code.py:93`） |
| M4 groupnorm | red0 | Y0BLOCK=4；X1BLOCK=1；Y0BLOCK_SUB=2；X1BLOCK_SUB=1；R4BLOCK_SUB=16；R3BLOCK_SUB=576 | simd_simt_template/True/1 | 32 | M4:92（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__4_inference_4.4/output_code.py:92`） |
| M5 groupnorm_large | red0 | Y0BLOCK=2；X1BLOCK=1；Y0BLOCK_SUB=1；X1BLOCK_SUB=1；R4BLOCK_SUB=32；R3BLOCK_SUB=256 | simd_simt_template/True/1 | 32 | M5:92（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__5_inference_5.5/output_code.py:92`） |
| M6 instancenorm | red0 | X0BLOCK=10；X0BLOCK_SUB=2；R1BLOCK_SUB=6400 | simd_simt_template/True/1 | 52 | M6:86（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__6_inference_6.6/output_code.py:86`） |
| M7 instancenorm_large | red0 | X0BLOCK=3；X0BLOCK_SUB=1；R1BLOCK_SUB=9216 | simd_simt_template/True/1 | 43 | M7:86（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__7_inference_7.7/output_code.py:86`） |
| M8 full_reduction | per0 | X0BLOCK=1；X0BLOCK_SUB=1；R1BLOCK_SUB=4096 | simd/False/1 | 2 | M8:79（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__8_inference_8.8/output_code.py:79`） |
| M8 full_reduction | per1 | best缺失；DSL固定 {'R0BLOCK_SUB': '2'} | 未记录 | 1 | M8:141（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__8_inference_8.8/output_code.py:141`） |
| M9 tail_block | red0 | Y0BLOCK=1；X1BLOCK=152；Y0BLOCK_SUB=1；X1BLOCK_SUB=7；R2BLOCK_SUB=1024 | simd_simt_template/True/1 | 54 | M9:84（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__9_inference_9.9/output_code.py:84`） |
| M10 modelA_286x64x1024 | red0 | Y0BLOCK=6；Y0BLOCK_SUB=1；X1BLOCK_SUB=64；R2BLOCK_SUB=128 | simd_simt_template/True/1 | 48 | M10:88（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__10_inference_10.10/output_code.py:88`） |
| M11 modelA_bs18_18x64x1024 | red0 | Y0BLOCK=1；X1BLOCK=32；Y0BLOCK_SUB=1；X1BLOCK_SUB=2；R2BLOCK_SUB=8192 | simd_simt_template/False/1 | 36 | M11:88（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__11_inference_11.11/output_code.py:88`） |
| M12 modelA_bs36_36x64x1024 | red0 | Y0BLOCK=2；X1BLOCK=32；Y0BLOCK_SUB=1；X1BLOCK_SUB=2；R2BLOCK_SUB=8192 | simd_simt_template/False/1 | 36 | M12:88（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__12_inference_12.12/output_code.py:88`） |
| M13 modelA_bs72_72x64x1024 | red0 | Y0BLOCK=4；X1BLOCK=24；Y0BLOCK_SUB=1；X1BLOCK_SUB=2；R2BLOCK_SUB=8192 | simd_simt_template/False/1 | 54 | M13:88（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__13_inference_13.13/output_code.py:88`） |
| M20 qcv3_dual_reduction_512x80x640 | red0 | Y0BLOCK=16；Y0BLOCK_SUB=1；X1BLOCK_SUB=80；R2BLOCK_SUB=64 | simd_simt_template/True/1 | 32 | M20:91（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__20_inference_20.20/output_code.py:91`） |
| M20 qcv3_dual_reduction_512x80x640 | poi1 | Z0BLOCK=16；Z0BLOCK_SUB=1；Y1BLOCK_SUB=512；X2BLOCK_SUB=8 | simt_only/未记录/32 | 32 | M20:194（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__20_inference_20.20/output_code.py:194`） |
| M20 qcv3_dual_reduction_512x80x640 | red2 | Y0BLOCK=16；R3BLOCK_SUB=1024；R4BLOCK_SUB=8 | simd_simt_template/False/1 | 32 | M20:297（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__20_inference_20.20/output_code.py:297`） |
| M21 qcv3_hotspot_17000x512 | red0 | X0BLOCK=304；X0BLOCK_SUB=1；R1BLOCK_SUB=8192 | simd_simt_template/False/1 | 56 | M21:106（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__21_inference_21.21/output_code.py:106`） |
| M22 qcv3_hotspot_2192x512 | red0 | X0BLOCK=40；X0BLOCK_SUB=1；R1BLOCK_SUB=8192 | simd_simt_template/False/1 | 55 | M22:106（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__22_inference_22.22/output_code.py:106`） |
| M23 welford_286x64x1024 | red0 | Y0BLOCK=6；Y0BLOCK_SUB=1；X1BLOCK_SUB=64；R2BLOCK_SUB=128 | simd_simt_template/True/1 | 48 | M23:84（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__23_inference_23.23/output_code.py:84`） |
| M24 cvr_stack_61x40x1536 | red0 | Y0BLOCK=7；X1BLOCK=8；Y0BLOCK_SUB=1；X1BLOCK_SUB=2；R2BLOCK_SUB=8192 | simd_simt_template/True/1 | 45 | M24:88（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__24_inference_24.24/output_code.py:88`） |
| M25 cvr_stack_54x40x1536 | red0 | Y0BLOCK=1；X1BLOCK=40；Y0BLOCK_SUB=1；X1BLOCK_SUB=2；R2BLOCK_SUB=8192 | simd_simt_template/False/1 | 54 | M25:88（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__25_inference_25.25/output_code.py:88`） |
| M26 cvr_stack_92x40x1536 | red0 | Y0BLOCK=2；Y0BLOCK_SUB=1；X1BLOCK_SUB=40；R2BLOCK_SUB=128 | simd_simt_template/True/1 | 46 | M26:88（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__26_inference_26.26/output_code.py:88`） |
| M27 cvr_add_permute_61x16x1024 | red0 | Y0BLOCK=3；X1BLOCK=8；Y0BLOCK_SUB=1；X1BLOCK_SUB=2；R2BLOCK_SUB=8192 | simd_simt_template/False/1 | 42 | M27:95（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__27_inference_27.27/output_code.py:95`） |
| M28 cvr_add_permute_61x8x1024 | red0 | Y0BLOCK=7；X1BLOCK=2；Y0BLOCK_SUB=1；X1BLOCK_SUB=2；R2BLOCK_SUB=8192 | simd_simt_template/False/1 | 36 | M28:95（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__28_inference_28.28/output_code.py:95`） |
| M29 cvr_add_permute_54x16x1024 | red0 | Y0BLOCK=1；X1BLOCK=16；Y0BLOCK_SUB=1；X1BLOCK_SUB=2；R2BLOCK_SUB=8192 | simd_simt_template/False/1 | 54 | M29:95（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__29_inference_29.29/output_code.py:95`） |
| M30 cvr_add_permute_54x8x1024 | red0 | Y0BLOCK=1；X1BLOCK=8；Y0BLOCK_SUB=1；X1BLOCK_SUB=2；R2BLOCK_SUB=8192 | simd_simt_template/False/1 | 54 | M30:95（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__30_inference_30.30/output_code.py:95`） |
| M31 cvr_add_permute_92x16x1024 | red0 | Y0BLOCK=2；Y0BLOCK_SUB=1；X1BLOCK_SUB=16；R2BLOCK_SUB=256 | simd_simt_template/True/1 | 46 | M31:95（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__31_inference_31.31/output_code.py:95`） |
| M32 cvr_add_permute_92x8x1024 | red0 | Y0BLOCK=2；Y0BLOCK_SUB=1；X1BLOCK_SUB=8；R2BLOCK_SUB=1024 | simd_simt_template/False/1 | 46 | M32:95（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__32_inference_32.32/output_code.py:95`） |
| M33 union_ln_mm_23x768 | red0 | X0BLOCK=1；X0BLOCK_SUB=1；R1BLOCK_SUB=8192 | simd_simt_template/False/1 | 23 | M33:91（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__33_inference_33.33/output_code.py:91`） |
| M34 union_residual_ln1_23x1x768 | red0 | X0BLOCK=1；X0BLOCK_SUB=1；R1BLOCK_SUB=8192 | simd_simt_template/False/1 | 23 | M34:100（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__34_inference_34.34/output_code.py:100`） |
| M35 union_residual_ln1_115x1x768 | red0 | X0BLOCK=3；X0BLOCK_SUB=1；R1BLOCK_SUB=8192 | simd_simt_template/False/1 | 39 | M35:100（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__35_inference_35.35/output_code.py:100`） |
| M36 union_residual_ln2_23x1x768 | red0 | X0BLOCK=1；X0BLOCK_SUB=1；R1BLOCK_SUB=8192 | simd_simt_template/True/1 | 23 | M36:109（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__36_inference_36.36/output_code.py:109`） |
| M37 union_residual_ln2_115x1x768 | red0 | X0BLOCK=3；X0BLOCK_SUB=1；R1BLOCK_SUB=8192 | simd_simt_template/False/1 | 39 | M37:109（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__37_inference_37.37/output_code.py:109`） |
| M39 zj_v306_ln512_2461x512 | red0 | X0BLOCK=48；X0BLOCK_SUB=2；R1BLOCK_SUB=8192 | simd_simt_template/False/1 | 52 | M39:91（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__39_inference_39.39/output_code.py:91`） |
| M42 zj_v306_ln512_512 | red0 | X0BLOCK=44；X0BLOCK_SUB=2；R1BLOCK_SUB=8192 | simd_simt_template/False/1 | 56 | M42:104（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__42_inference_42.42/output_code.py:104`） |
| M51 zj_v316fr_ln512_4854x512 | red0 | X0BLOCK=88；X0BLOCK_SUB=2；R1BLOCK_SUB=8192 | simd_simt_template/False/1 | 56 | M51:91（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__51_inference_51.51/output_code.py:91`） |
| M53 zj_v316fr_multi2ln_64_4854x8x64 | red0 | Y0BLOCK=88；Y0BLOCK_SUB=8；X1BLOCK_SUB=8；R2BLOCK_SUB=128 | simd_simt_template/True/1 | 56 | M53:91（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__53_inference_53.53/output_code.py:91`） |
| M57 zj_djw_multi2ln_64_1 | poi0 | best缺失；DSL固定 {} | 未记录 | 1 | M57:79（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:79`） |
| M57 zj_djw_multi2ln_64_1 | poi1 | best缺失；DSL固定 {} | 未记录 | 1 | M57:125（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:125`） |
| M57 zj_djw_multi2ln_64_1 | poi2 | X0BLOCK=1；X0BLOCK_SUB=1 | simd_simt_template/False/1 | 2 | M57:189（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:189`） |
| M57 zj_djw_multi2ln_64_1 | poi3 | X0BLOCK=96；X0BLOCK_SUB=96 | simd_simt_template/True/1 | 1 | M57:249（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:249`） |
| M57 zj_djw_multi2ln_64_1 | poi4 | X0BLOCK=48；X0BLOCK_SUB=48 | simd_simt_template/False/1 | 2 | M57:294（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:294`） |
| M57 zj_djw_multi2ln_64_1 | poi5 | X0BLOCK=92；X0BLOCK_SUB=92 | simd_simt_template/False/1 | 1 | M57:340（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:340`） |
| M57 zj_djw_multi2ln_64_1 | poi6 | X0BLOCK=64；X0BLOCK_SUB=64 | simd_simt_template/True/1 | 2 | M57:389（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:389`） |
| M57 zj_djw_multi2ln_64_1 | per7 | Y0BLOCK=5；Y0BLOCK_SUB=5；X1BLOCK_SUB=64；R2BLOCK_SUB=15 | simd_simt_template/False/1 | 19 | M57:444（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:444`） |
| M57 zj_djw_multi2ln_64_1 | poi8 | Y0BLOCK=11；Y0BLOCK_SUB=11；X1BLOCK_SUB=480 | simd_simt_template/True/1 | 9 | M57:504（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:504`） |
| M57 zj_djw_multi2ln_64_1 | poi9 | Y0BLOCK=5；Y0BLOCK_SUB=5；X1BLOCK_SUB=512 | simd_simt_template/True/1 | 19 | M57:571（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:571`） |
| M57 zj_djw_multi2ln_64_1 | triton_for_fused_10 | NPU_SUBKERNEL=-1；X0BLOCK_0=6112；X0BLOCK_SUB_0=6112；X0BLOCK_1=1472；X0BLOCK_SUB_1=736；X0BLOCK_2=5888；X0BLOCK_SUB_2=5888；X0BLOCK_3=2928；X0BLOCK_SUB_3=2928 | simd_simt_template/True/1 | 36 | M57:620（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:620`） |
| M57 zj_djw_multi2ln_64_1 | triton_for_fused_11 | NPU_SUBKERNEL=-1；X1BLOCK_SUB_0=3072；Y0BLOCK_0=3；Y0BLOCK_SUB_0=3；Y0BLOCK_1=80；Y0BLOCK_SUB_1=80；Y0BLOCK_2=96；Y0BLOCK_SUB_2=96；Y0BLOCK_3=96；Y0BLOCK_SUB_3=96 | simd_simt_template/True/1 | 35 | M57:712（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:712`） |
| M57 zj_djw_multi2ln_64_1 | red12 | Y0BLOCK=3；X1BLOCK=8；Y0BLOCK_SUB=1；X1BLOCK_SUB=2；R2BLOCK_SUB=8192 | simd_simt_template/False/1 | 42 | M57:841（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__57_inference_57.57/output_code.py:841`） |

新增DJW6505实际配置及PMU如下，三个red实际R8192；表中注明best和DSL固定值的差异：

| kernel | best参数 / DSL固定参数 | mode / multibuffer / warps | grid | DSL |
| --- | --- | --- | ---: | --- |
| triton_red_fused_add_native_layer_norm_unsqueez_0 | Y0BLOCK=2；Y0BLOCK_SUB=2；X1BLOCK_SUB=64；R2BLOCK_SUB=64；DSL固定{'X1BLOCK_SUB': '64'} | simd_simt_template/True/1 | 46 | M59:99（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__59_inference_59.59/output_code.py:99`） |
| triton_red_fused_add_native_layer_norm_unsqueez_1 | Y0BLOCK=2；Y0BLOCK_SUB=1；X1BLOCK_SUB=304；R2BLOCK_SUB=32；DSL固定{'X1BLOCK_SUB': '300'} | simd_simt_template/False/1 | 46 | M59:217（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__59_inference_59.59/output_code.py:217`） |
| triton_red_fused_add_native_layer_norm_unsqueez_2 | Y0BLOCK=2；Y0BLOCK_SUB=1；X1BLOCK_SUB=56；R2BLOCK_SUB=128；DSL固定{'X1BLOCK_SUB': '56'} | simd_simt_template/True/1 | 46 | M59:335（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__59_inference_59.59/output_code.py:335`） |
| triton_poi_fused_add_div_mul_tanh_3 | Y0BLOCK=2；Y0BLOCK_SUB=1；X1BLOCK_SUB=6512 | simd_simt_template/False/1 | 46 | M59:451（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__59_inference_59.59/output_code.py:451`） |

qcv/cvr/union/Welford286的OP拆解如下，数值为每forward的Total/10；
括号Count是10次forward总调用数，compiled三kernel按DSL顺序red0→poi1→red2。

| case | eager各OP贡献 us (Count) | compiled各任务贡献 us (Count) |
| --- | --- | --- |
| qcv3_dual_reduction_512x80x640 | Add 3510.6355 (20) + LayerNormV4 1843.2854 (20) + Transpose 1593.4877 (10) | red0 1410.2217 (10) + poi1 3508.9285 (10) + red2 3481.3103 (10) |
| qcv3_hotspot_17000x512 | LayerNormV4 790.9944 (20) | red0 833.1638 (10) |
| qcv3_hotspot_2192x512 | LayerNormV4 82.1465 (20) | red0 105.3303 (10) |
| welford_286x64x1024 | LayerNormV4 832.3828 (10) | red0 1193.2013 (10) |
| cvr_stack_61x40x1536 | LayerNormV4 123.5355 (10) | red0 60.9493 (10) |
| cvr_stack_54x40x1536 | LayerNormV4 33.8308 (10) | red0 35.9254 (10) |
| cvr_stack_92x40x1536 | LayerNormV4 54.8341 (10) | red0 81.6060 (10) |
| cvr_add_permute_61x16x1024 | LayerNormV4 17.3646 (10) + Add 15.6084 (10) + Transpose 9.2620 (10) | red0 32.8651 (10) |
| cvr_add_permute_61x8x1024 | LayerNormV4 11.0241 (10) + Add 9.8148 (10) + Transpose 6.6244 (10) | red0 20.6800 (10) |
| cvr_add_permute_54x16x1024 | LayerNormV4 16.4995 (10) + Add 14.0895 (10) + Transpose 8.5052 (10) | red0 23.2212 (10) |
| cvr_add_permute_54x8x1024 | LayerNormV4 10.1705 (10) + Add 9.0579 (10) + Transpose 6.8572 (10) | red0 13.3444 (10) |
| cvr_add_permute_92x16x1024 | LayerNormV4 24.8545 (10) + Add 21.4270 (10) + Transpose 10.8847 (10) | red0 63.9541 (10) |
| cvr_add_permute_92x8x1024 | LayerNormV4 14.5760 (10) + Add 13.1518 (10) + Transpose 7.9722 (10) | red0 42.9830 (10) |
| union_ln_mm_23x768 | MatMulV3 9.7304 (10) + LayerNormV4 4.9658 (10) | MatMulV3 9.9746 (10) + red0 3.3526 (10) |
| union_residual_ln1_23x1x768 | Add 6.6968 (20) + LayerNormV4 5.0016 (10) | red0 6.7599 (10) |
| union_residual_ln1_115x1x768 | Add 9.2942 (20) + LayerNormV4 6.4283 (10) | red0 10.0594 (10) |
| union_residual_ln2_23x1x768 | Add 12.6399 (40) + LayerNormV4 4.9788 (10) | red0 6.3834 (10) |
| union_residual_ln2_115x1x768 | Add 18.4192 (40) + LayerNormV4 6.5886 (10) | red0 9.8707 (10) |

代表PMU的每次OP调用均值如下，单位us；MTE字段不代表独立可相加的访存时间或字节流量。

| case | 侧 | OP | Count | Block | Duration | AIV | Vec | Scalar | MTE2 | MTE3 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qcv3_dual_reduction_512x80x640 | eager | Add | 20 | 56 | 1755.3178 | 1755.0230 | 385.0731 | 472.3391 | 1747.3880 | 345.4349 |
| qcv3_dual_reduction_512x80x640 | eager | LayerNormV4 | 20 | 56 | 921.6427 | 921.3670 | 645.3127 | 103.8834 | 871.3518 | 792.2590 |
| qcv3_dual_reduction_512x80x640 | eager | Transpose | 10 | 56 | 1593.4877 | 1593.2250 | 0.0000 | 9.4634 | 1496.3632 | 93.0537 |
| qcv3_dual_reduction_512x80x640 | compiled | poi1 | 10 | 32 | 3508.9285 | 3508.6670 | 3507.7237 | 1.0186 | 0.0040 | 0.0010 |
| qcv3_dual_reduction_512x80x640 | compiled | red2 | 10 | 32 | 3481.3103 | 3481.0450 | 1625.9532 | 169.0396 | 2537.6372 | 329.2950 |
| qcv3_dual_reduction_512x80x640 | compiled | red0 | 10 | 32 | 1410.2217 | 1409.8990 | 1168.9048 | 750.2343 | 1384.0024 | 7.1457 |
| welford_286x64x1024 | eager | LayerNormV4 | 10 | 56 | 832.3828 | 832.0320 | 254.4950 | 135.9927 | 793.2271 | 721.6021 |
| welford_286x64x1024 | compiled | red0 | 10 | 48 | 1193.2013 | 1192.8580 | 354.2757 | 126.3509 | 1152.3602 | 311.6351 |
| cvr_stack_54x40x1536 | eager | LayerNormV4 | 10 | 56 | 33.8308 | 33.4790 | 31.1976 | 16.2939 | 8.4112 | 12.0686 |
| cvr_stack_54x40x1536 | compiled | red0 | 10 | 54 | 35.9254 | 35.6020 | 32.9336 | 6.2261 | 11.2408 | 10.8845 |
| cvr_stack_92x40x1536 | eager | LayerNormV4 | 10 | 56 | 54.8341 | 54.4760 | 52.2045 | 26.3777 | 13.8354 | 19.8320 |
| cvr_stack_92x40x1536 | compiled | red0 | 10 | 46 | 81.6060 | 81.2560 | 77.1381 | 39.9852 | 47.0958 | 20.7094 |
| cvr_add_permute_92x16x1024 | eager | LayerNormV4 | 10 | 55 | 24.8545 | 24.5830 | 21.9533 | 11.9667 | 8.6499 | 8.8073 |
| cvr_add_permute_92x16x1024 | eager | Add | 10 | 56 | 21.4270 | 21.0900 | 18.1718 | 15.0474 | 16.8327 | 7.2137 |
| cvr_add_permute_92x16x1024 | eager | Transpose | 10 | 56 | 10.8847 | 10.6160 | 0.0000 | 3.2273 | 6.5539 | 5.2754 |
| cvr_add_permute_92x16x1024 | compiled | red0 | 10 | 46 | 63.9541 | 63.6020 | 44.3146 | 29.3668 | 26.6513 | 17.2482 |
| union_ln_mm_23x768 | eager | MatMulV3 | 10 | 28 | 9.7304 | 9.4350 | 0.1826 | 1.6127 | 1.2735 | 0.0622 |
| union_ln_mm_23x768 | eager | LayerNormV4 | 10 | 23 | 4.9658 | 4.6180 | 1.1944 | 1.5418 | 1.0769 | 1.7497 |
| union_ln_mm_23x768 | compiled | MatMulV3 | 10 | 28 | 9.9746 | 9.6470 | 0.1695 | 1.7736 | 1.1326 | 0.0588 |
| union_ln_mm_23x768 | compiled | red0 | 10 | 23 | 3.3526 | 3.0160 | 1.3203 | 0.9267 | 0.8350 | 0.3463 |
| union_residual_ln2_23x1x768 | eager | Add | 40 | 29/46 | 3.1600 | 2.8655 | 0.4634 | 1.7288 | 0.9082 | 0.2522 |
| union_residual_ln2_23x1x768 | eager | LayerNormV4 | 10 | 23 | 4.9788 | 4.7040 | 1.2019 | 1.5521 | 1.1035 | 1.8304 |
| union_residual_ln2_23x1x768 | compiled | red0 | 10 | 23 | 6.3834 | 6.0490 | 1.7812 | 1.4143 | 2.2388 | 2.1254 |


DJW6505每forward eager=Add1007.3764(Count80)+LN834.0341(30)+Muls18.3935(40)+Cast15.8515(40)+Tanh10.6835(20)+Mul4.2847(10)，
compiled=red0 231.2568+red1 2068.0622+red2 191.6500+poi3 9.1465（各Count10）。
整体1890.6237→2500.1155 us，增量609.4918 us；red1占compiled82.72%，应优先核这一混合kernel，
不能从2068.0622 us里自行拆出统计、add或仿射独立耗时。

| DJW6505侧 | OP | Count | Block | Duration均值 us | AIV us | Vec us | Scalar us | MTE2 us | MTE3 us |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| eager | Add | 80 | 43/46/56 | 125.9220 | 125.6395 | 58.2274 | 44.7952 | 121.5550 | 45.6887 |
| eager | LayerNormV4 | 30 | 56 | 278.0114 | 277.7350 | 204.6271 | 34.3863 | 246.3206 | 204.7692 |
| eager | Muls | 40 | 56 | 4.5984 | 4.3300 | 0.4982 | 1.2081 | 1.1175 | 0.4325 |
| eager | Cast | 40 | 56 | 3.9629 | 3.6923 | 0.2969 | 1.1619 | 1.1085 | 0.4240 |
| eager | Tanh | 20 | 56 | 5.3417 | 5.0680 | 2.3096 | 1.0512 | 0.9087 | 0.3322 |
| eager | Mul | 10 | 43 | 4.2847 | 4.0160 | 0.6886 | 0.9552 | 1.8781 | 0.5710 |
| compiled | triton_red_fused_add_native_layer_norm_unsqueez_1 | 10 | 46 | 2068.0622 | 2067.7940 | 1117.9622 | 226.3560 | 847.8378 | 491.5572 |
| compiled | triton_red_fused_add_native_layer_norm_unsqueez_0 | 10 | 46 | 231.2568 | 230.9010 | 146.1516 | 59.5384 | 207.0855 | 78.7990 |
| compiled | triton_red_fused_add_native_layer_norm_unsqueez_2 | 10 | 46 | 191.6500 | 191.3790 | 174.1950 | 66.3248 | 156.9934 | 38.8985 |
| compiled | triton_poi_fused_add_div_mul_tanh_3 | 10 | 46 | 9.1465 | 8.8800 | 4.5854 | 1.5396 | 2.5662 | 0.6748 |

首14基础算子的DSL/PMU证据及候选优化仍成立，配置均取本次perf6：

1. LN 的 DSL 在 M0:103（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__0_inference_0.0/output_code.py:103`） 和 M0:117（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__0_inference_0.0/output_code.py:117`） 各遍历 R 两轮，
   输入 load 分别在 M0:106（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__0_inference_0.0/output_code.py:106`） 和 M0:120（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__0_inference_0.0/output_code.py:120`）；统计使用标量 int32 tile_count、
   uniform-count update 和 centered combine（M0:102（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__0_inference_0.0/output_code.py:102`）、M0:109（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__0_inference_0.0/output_code.py:109`）、M0:112（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__0_inference_0.0/output_code.py:112`））。
   compiled Vec 均值为 202.4638/200.2813 us，eager 为 114.7303/114.7248 us，
   compiled MTE2 为 241.5352/248.3222 us，eager 为 357.8301/357.2227 us。
   因此单凭“生成两次 tl.load”不能断言是 GM 重读拖慢；管线并不相加。候选是减少 update/merge 依赖、
   结合外层 row tile 调整 Rtile，并核对大 Rtile 下 load 复用和寄存/UB压力；是否已有 CSE 或冗余状态消除须看 IR。

2. tail 使用 R8191、Rsub1024，M9:93（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__9_inference_9.9/output_code.py:93`） 得到每 pass 8 轮；
   M9:112（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__9_inference_9.9/output_code.py:112`） 以静态 lane 权重合并，1023 个 lane 权重 8、最后一个 lane 权重 7，
   并传 known_count=8191。这里采用 centered helper，不是 E[x²]-E[x]²。
   helper 源证据：`aae6b075:torch_npu/_inductor/runtime/triton_helpers.py:150`，
   157–165 行用 weighted mean、centered delta² 和静态总 count。
   Xblock152/Xsub7 使 M9:91（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__9_inference_9.9/output_code.py:91`） 有 22 轮、154 lane 计算，
   M9:99（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__9_inference_9.9/output_code.py:99`） 限定当前 program 的 152 行，防止多出的两 lane 与下一 program 重叠；
   最后一个 program 144 行有效，22 轮中 20 轮全有效、1 轮 4 行有效、1 轮全 mask。
   本次 tail 慢 23.98%，Vec219.5695 us、Scalar66.8269 us、MTE2 302.1865 us。
   候选是调整外层 tile 的整齐度及 Rtile 来减少 mask/循环工作，同时保留不整除 R 的静态权重与稳定合并。
   不能仅用 R8191 对比 R8192 宣称全部差值来自尾 mask，因为配置、管线和输出跨度均有差异。

3. full reduction 当前分成两个 kernel。M8:80（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__8_inference_8.8/output_code.py:80`） 固定第一阶段 R4096，
   M8:91（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__8_inference_8.8/output_code.py:91`）、M8:93（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__8_inference_8.8/output_code.py:93`） 计算 centered partial mean/M2，
   M8:98（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__8_inference_8.8/output_code.py:98`） 写出两组 partial；M8:142（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__8_inference_8.8/output_code.py:142`）、M8:151（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__8_inference_8.8/output_code.py:151`） 处理两个 partial。
   wrapper 分别 launch 两 kernel（M8:187（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__8_inference_8.8/output_code.py:187`）、M8:194（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__8_inference_8.8/output_code.py:194`）），
   PMU 对应 Block2/Block1、Duration1.8697/1.3591 us，共3.2288 us；eager ReduceVar 为2.9132 us。
   第二 kernel 占 compiled 设备时间42.09%。候选是评估小张量全规约的一次 centered reduction，
   避免 partial buffer 与第二 kernel；具体收益、选型规则及精度必须单独验证。

4. BN/GN/IN 本次全规约 tile 均整除轴长度；BN/GN 的 full-tile 分支采用 uniform_count 状态更新与合并，
   BN 证据为 M2:114（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__2_inference_2.2/output_code.py:114`）、M2:136（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__2_inference_2.2/output_code.py:136`），GN 为 M4:124（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__4_inference_4.4/output_code.py:124`）、M4:152（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__4_inference_4.4/output_code.py:152`）。
   BNsmall/large 每 program 逐个处理 2/5 个 channel，统计与输出每 channel 各一次 Rtile；
   affine 在 BN M2:140（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__2_inference_2.2/output_code.py:140`） 按 channel 加载，GN 在 M4:163（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__4_inference_4.4/output_code.py:163`） 按 `r4+16*x1` 加载，
   BN/GN 的统计、归一化和 affine 被一个 kernel 融合。BNsmall 的 eager 为 BatchNorm7.1535 + Fill2.9785 us；
   INsmall/large eager 的 4 Fill 贡献分别为5.7731/5.7723 us。compiled 均只有一个 kernel，
   因而 eager 差距的一部分来自辅助 Fill 的融合消除，不能把全部收益归因 Welford 算术。
   GN/BN DSL 中还可见 weight 初始化及 full-tile 的 weight_next，
   但 full-tile 的最终合并使用 tile_count，不需要 carried weight；是否消除真实 UB 状态要看 IR。
   候选是验证 full-tile 状态消除、逐 channel 与向量多 channel 的取舍，配合 tile 和 multibuffer 测试。

5. ModelA 标签含 1024，但实际输入是 `(batch,512,64,16)` 的 stride `(524288,16,8192,1)`，
   每行 normalized R=8192，见 M10:176（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__10_inference_10.10/output_code.py:176`） 与 M10:81（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__10_inference_10.10/output_code.py:81`）。
   eager 每 forward 有 TensorMove+LayerNorm 两 kernel，compiled 用一个 permute/view+LN 融合 kernel；
   base286 在 M10:90（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__10_inference_10.10/output_code.py:90`） 保留全部64外层 channel、Rsub128，每 pass64轮，Block48。
   bs18 实际 Rsub8192/Xsub2、Xblock32、Yblock1，Block36，而 eager TensorMove/LayerNorm Block为50/55；
   compiled47.5670 us 比 eager总32.8561 us 慢44.77%，Vec27.3640 us、MTE2 22.3967 us。
   bs36/72 的本次配置和时间不同，不能从一个 batch 的最优 tile 直接推另一个 batch；
   候选是针对可用并行 program 数与单 program row/R工作量联合搜索，核对 load布局和 full-R状态复用。
   本次 bs18 grid36，基础 LN grid54/56；低占用仍需低层与硬件信息验证。

新增路径的事实与候选：

6. qcv双LN本次从eager的5次OP（2Add、2LN、1Transpose）变为3次kernel，但整体仍慢1453.0519 us。
   red0使用Y16/Ysub1/Xsub80/R64，LN1统计沿R8192遍历128轮，归一化输出在后续poi1；
   poi1使用SIMT_ONLY、32 warps、Z16/Zsub1/Ysub512/Xsub8；red2使用Y16/R3sub1024/R4sub8、full-tile。
   poi1在 M20:211（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__20_inference_20.20/output_code.py:211`）–M20:217（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__20_inference_20.20/output_code.py:217`） 有7个load，M20:228（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__20_inference_20.20/output_code.py:228`） 线性store；
   red2输入在 M20:317（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__20_inference_20.20/output_code.py:317`） 与 M20:353（外部证据：`<task>/evidence/runs/<perf-run>/torch_compile_debug/<debug-trace>/torchinductor/model__20_inference_20.20/output_code.py:353`） 以 `r4+8*x1+640*r3+655360*y0` 读取，
   不能说poi已经物化成LN2连续输入。poi PMU Vec3507.7237 us、MTE2/MTE3近零只是所报字段，
   DSL明确有内存访问，不能称无内存成本或纯计算瓶颈。候选是核SIMT layout访问及后续统计的布局衔接，
   再验证归一化输出与重排是否可形成更适合后续R轴的物化布局；具体读写字节及阶段收益需低层/实验。

7. Welford286只含一轮LN，没有ModelA eager的额外TensorMove；本次compiled1193.2013 vs eager832.3828 us。
   实际Y6/Ysub1/Xsub64/R128、grid48，每pass64轮；MTE2均值1152.3602 us，eager793.2271 us，
   Vec354.2757 vs254.4950 us。它是比full reduction更优先的优化目标；需联动外层tile、Rtile与pipeline验证，
   不能将MTE2值直接当成完整瓶颈贡献或物理带宽。

8. cvr_stack54使用Xsub2/R8192、grid54；stack92保留Xsub40/R128、grid46。
   本次54整体慢2.0946 us，92慢26.7719 us，92的Vec77.1381/Scalar39.9852/MTE2 47.0958 us。
   cvr_add54/61的full-R配置整体较快，92x16选R256、92x8选R1024并分别慢6.7879/7.2830 us。
   这些是不同shape及所选配置，不能把相邻batch差异当固定tile的收益；候选是核full-R与looped-R规则及输出布局。

9. union_ln_mm保留外部MatMul：compiledLN3.3526 + MatMul9.9746 us，eagerLN4.9658 + MatMul9.7304 us；
   MatMul AIC均值分别9.626/9.412 us，LN actual R8192，标签768不是R。
   其他union残差LN把2/4个eager Add融合进一个red kernel，因此总收益含辅助OP消除，不能全部归Welford算术。
   DJW64_1本次实际PASS、生成13个kernel（含2个SequentialCombo），不能把其整体时间只解释为LN；
   具体辅助任务需按OP JSON和wrapper分组。

以上是本次完整perf6证据与待验证候选，没有执行修改版kernel。PMU自身不能证明具体访存字节、
物理带宽、占用或重叠收益；获胜IR和布局分析见另行维护的kernel-analysis.md。
正式分支判断仍待fresh master+最新PR物理卡6完整采样和同输入精度结果；本报告PASS/FAIL是性能阈值状态。
