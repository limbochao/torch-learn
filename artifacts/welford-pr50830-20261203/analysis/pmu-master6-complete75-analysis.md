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

完整 master6 / perf6 的 75 对用例采样已核完。master 为 34 PASS / 41 PERFORMANCE_FAIL，perf 为 42 PASS / 33 PERFORMANCE_FAIL；两方均无 compile、runtime 或 sampling error。这里的 PASS/FAIL 是原脚本的性能断言，准确性结果写稿时仍待根任务完成。CVR61、M53、v306 三 LN 等 eager 窗口漂移，以及 master M67 同组长任务仍需按原 case / default autotune 复测；保留原均值、原排名和粗复测标记。

master source `c8e136c96e2de5c7ce798f6fd169178552d9040e`，perf source `aae6b0753df1070c5d5ec432ca533ba3322bfbab`。两轮 physical_device_actual=6 / logical0，环境为 <case-env>，torch 2.13.0+cpu、torch_npu 2.13.0.dev20261129、Triton 3.6.0，Welford=True、LayerNormV4=False。两份 collected.json 的75个 nodeid 顺序完全一致，source_manifest 的标准脚本 SHA256 同为 `9fd694577eca150b06250d7a07e7f3301550be3beb65541c8c8e7ea186cd7c4a`。来源：master environment（外部证据：`<task>/evidence/runs/<master-run>/environment.json:1`）、perf environment（外部证据：`<task>/evidence/runs/<perf-run>/environment.json:1`） 与各 source_manifest。

| 审核项 | master complete75 | perf complete75 |
| --- | ---: | ---: |
| 完整 pair / profile | 75 / 150 | 75 / 150 |
| op_statistic OP Type 行总数 | 318 | 317 |
| kernel_details / OP Count 总和 | 5100 | 5090 |
| 非 SQE task_time 总数（含合法 runtime） | 5240 | 5230 |
| runtime extra task 单列 | 140 | 140 |
| SQE 占位项，排除计时 | 300 | 300 |
| 匹配 detail/task 最大 Duration 差 µs | 0 | 0 |
| PMU解析 errors / 逐profile issues | 0 / 0 | 0 / 0 |

全部 OP Count 均为正的10整数倍，profile 不为空；每个 OP 的 detail Count、Duration Total 与 op_statistic Count/Total 一致。按 device/stream/task 精确匹配的 Duration 与 task_time 一致。标准时间为全部 OP Total/10，multi-LN Count20/30 仍按10次 forward 计时；不把 pipeline、SQE 或 runtime extra 叠加到标准耗时。worker_exit_code=1 对应性能断言失败，不是执行中断。

PMU 使用 CSV 实际26个 aic/aiv 字段；master318个OP行都有有限的 aiv_time 数值。其他字段若缺失/N/A，汇总保留 null；合法实测零保留零。字段均值是每次 kernel 调用口径，各管线可能重叠，不能相加成 Duration，也不能凭 MTE 比例推定带宽或访存字节。Block Num/grid 是 program 数，与物理核心占用率严格区分。

原脚本四项 fullgraph 都已成功编译、运行和完成采样；最终 master 性能结果为2PASS2FAIL，perf为4PASS。依据原脚本 :52–56 的集合、:254 的 fullgraph参数，以及最终 case_reports；不能把编译成功混写为性能PASS。

| fullgraph case | master eager / compiled µs | master性能状态 | perf性能状态 |
| --- | --- | --- | --- |
| `zj_djw_multi2ln_64_1` | 97.2580 / 93.7128 | PASS | PASS |
| `zj_djw_multi2ln_64_64` | 95.3451 / 139.3905 | PERFORMANCE_FAIL | PASS |
| `zj_djw_multi4ln_32_32` | 201.4473 / 397.0491 | PERFORMANCE_FAIL | PASS |
| `zj_djw_multi4ln_64_64` | 69.2735 / 64.0460 | PASS | PASS |

配置审核共75个model、136个生成kernel，136个均匹配到当前compiled profile OP。129个匹配到best_config，7个未收集到匹配best_config，保留null（全部为实际执行的full-fill小kernel，不视为编译失败）。perf为135个生成kernel /127个best/8个null。配置匹配使用DSL block符号兼容、split axes与实际PMU grid，不按cache shard首文件猜选；SequentialCombo 单独保留其组合布局。

| master未收集匹配best_config | 实际执行kernel |
| --- | --- |
| M57 `zj_djw_multi2ln_64_1` | `triton_poi_fused_full_0` |
| M57 `zj_djw_multi2ln_64_1` | `triton_poi_fused_full_1` |
| M60 `zj_djw_multi2ln_64_64` | `triton_poi_fused_full_8` |
| M60 `zj_djw_multi2ln_64_64` | `triton_poi_fused_full_10` |
| M70 `zj_djw_multi4ln_32_32` | `triton_poi_fused_full_3` |
| M70 `zj_djw_multi4ln_32_32` | `triton_poi_fused_full_5` |
| M71 `zj_djw_multi4ln_64_64` | `triton_poi_fused_full_2` |

M66 `zj_djw_ln256_u3_368x256_1` 为cache hit，trace目录未被收集。已从本轮master run.log :18837–19034原样恢复代码，:19036有model66 trace记录，AOT65复用来源与model65收集代码一致（仅日志最后多一空行）。恢复源 SHA256 `8201b8db6263af3cb43c7e4d8932a78e769db88f245f567d29b3b04098e06bc7`，来源记录在configs JSON；没有用perf/历史代码填补。

配置的完整kernel类型、axis hints、DSL固定tile、best_config与winner hash见 master6-configs-complete75.json（外部证据：`<task>/master6-configs-complete75.json:1`）。136 kernel metadata类型为：{'simt_template': 116, 'simd': 8, 'simt_only': 1, 'simd_simt_mix': 11}。这些是codegen类型；实际compile_mode、MB与配置另存，不等同于物理占用。

两条master粗复测flag保留：

- M67 `zj_djw_multi3ln_64_64` compiled red_convert_element_type_native_la_0：Name/InputShapes(92,1,8192;8192;8192)/dtype(FLOAT;FLOAT16;FLOAT16)/Block46仅一个Count30组，Min5.776、Max2883.918、均值112.927733 µs，组内Max/Min499.293283。不是异质shape混合；20余次约6µs，还存在309.697µs任务。该OP标准forward338.7832µs，整个case353.3465µs。最慢task1645192 Duration2883.918，而aiv_time34.87、Wait0；该组aiv_time均8.334µs，不凭字段差异推定停顿根因。建议保留在原case/default复测范围，均值不删。
- M59 `zj_djw_multi3ln_64_6505` eagerAdd粗Max/Min190.109：按Name/InputShapes/dtype/Block分为6组，组内ratio1.009612–1.310928，没有同组>=10。小(8192;753664)组Count30，其余5组Count10；粗flag来自异质形状/Block的算子聚合，不能称随机停顿或采样异常。其master真实gap+1937.8208µs /perf+609.4918µs仍值得复测。

全部master四字段分组共382组、覆盖5100条detail；只有M67上述组达到>=10。同一形状组也不保证数据值相同；Fill的InputShapes为空不能据此认定输出extent相同。

| eager跨窗口明显变化 | master eager µs | perf eager µs | 较大/较小倍数 | 样本解释 |
| --- | ---: | ---: | ---: | --- |
| `zj_v306_multi3ln_64_61x64x64` | 607.8048 | 2207.8527 | 3.63250 | perf三种shape组内均有长尾；master三组ratio仅1.0223/1.0128/1.0374 |
| `cvr_stack_61x40x1536` | 37.4949 | 123.5355 | 3.29473 | 同组perf71.554–377.056，master36.977–38.192；粗flag未命中 |
| `zj_v316fr_multi2ln_64_4854x8x64` | 4401.4607 | 1794.7403 | 2.45242 | master同组948.779–5202.161；最慢Duration与aiv_time未同步增长 |
| `instancenorm` | 19.3033 | 16.3735 | 1.17894 | masterBatchNorm同组9.983–30.816；四次Fill亦变化 |

M53 master原PASS使用eager4401.4607µs，对照perf eager1794.7403µs，不能解释成稳定优于eager。master compiled2678.2682、perf2268.9011；两方每profile20同shape调用，配置分别Y88/Ysub2/Xsub8/R256与Y88/Ysub8/Xsub8/R128。CVR61和v306 triple-LN同样存在eager基线漂移。其余71项的eager跨窗口最大较大/较小倍数为1.07298；不自动据此删样本或增加粗flag。instancenorm约17.9%变化也单列，窗口内缺乏>=10不等于无漂移。

本轮原始compiled均值中，perf小于master64项，master小于perf11项；这是未交错复测的逐case描述，不是最终性能收益结论。原性能状态交叉为：两方PASS32、两方FAIL31、masterFAIL/perfPASS10、masterPASS/perfFAIL2。CVR61、v306 triple-LN、M53以及M67须结合复测再解释；准确性结果另待根任务。

按master相对本轮eager的绝对gap排序，保留所有原始值：

| case | master gap µs | perf gap µs | 备注 |
| --- | ---: | ---: | --- |
| `zj_djw_multi3ln_64_6505` | 1937.8208 | 609.4918 | Add粗flag为异质聚合；mixed kernel阶段时间不能虚拆 |
| `qcv3_dual_reduction_512x80x640` | 1365.1199 | 1453.0519 | 3 kernel含归约/重排，不能凭名字虚拆混合阶段 |
| `zj_v306_multi2ln_64_2461x8x64` | 561.3287 | 372.3933 |  |
| `welford_286x64x1024` | 465.7152 | 360.8185 |  |
| `zj_v306_multi3ln_64_61x64x64` | 332.6666 | -1464.7882 | eager跨窗口漂移，待复测 |
| `zj_djw_multi3ln_64_64` | 289.0192 | -37.8527 | 同组长任务，待复测 |
| `zj_v306_multi2ln_32_744x8x32` | 281.0291 | 149.6524 |  |
| `zj_v316fr_multi2ln_32_1216x8x32` | 261.4421 | 98.1475 |  |
| `zj_djw_multi4ln_32_32` | 195.6018 | 5.8658 |  |
| `zj_v316fr_multi3ln_64_54x64x64` | 189.5302 | 99.0868 |  |
| `zj_djw_multi5ln_32_32` | 165.4311 | 44.9079 |  |
| `tail_block` | 125.0012 | 90.0210 |  |

代表kernel的真实PMU字段，均为每次调用口径，Duration为该OP Total/Count；同case多个OP的Total/10方可相加为标准时间：

| model / 分支 / OP | Count | Duration均值 µs | Vec µs | Scalar µs | MTE2 µs | MTE3 µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 / master / `triton_poi_fused_native_group_norm_1` | 10 | 8.2619 | 1.1708 | 1.6837 | 5.5581 | 2.3615 |
| M4 / master / `triton_red_fused_native_group_norm_0` | 10 | 5.8787 | 3.7767 | 1.4684 | 1.9557 | 1.1344 |
| M4 / perf / `triton_red_fused_native_group_norm_0` | 10 | 7.0659 | 3.9864 | 1.8368 | 1.9816 | 1.3127 |
| M8 / master / `triton_red_fused_var_mean_0` | 10 | 3.2063 | 2.0856 | 1.6242 | 1.1167 | 0.1654 |
| M8 / perf / `triton_per_fused_var_mean_0` | 10 | 1.8697 | 0.6876 | 0.6119 | 0.2734 | 0.5364 |
| M8 / perf / `triton_per_fused_var_mean_1` | 10 | 1.3591 | 0.2429 | 0.5364 | 0.2719 | 0.1201 |
| M20 / master / `triton_poi_fused_add_clone_native_layer_norm_pe_1` | 10 | 3503.4817 | 3502.1061 | 0.7624 | 0.0040 | 0.0010 |
| M20 / master / `triton_red_fused__unsafe_view_add_clone_native__2` | 10 | 3047.6800 | 2028.9502 | 259.0653 | 2884.5816 | 321.6917 |
| M20 / master / `triton_red_fused_add_native_layer_norm_permute_0` | 10 | 1767.7227 | 1754.6854 | 723.8928 | 1497.8905 | 6.5928 |
| M20 / perf / `triton_poi_fused_add_clone_native_layer_norm_pe_1` | 10 | 3508.9285 | 3507.7237 | 1.0186 | 0.0040 | 0.0010 |
| M20 / perf / `triton_red_fused__unsafe_view_add_clone_native__2` | 10 | 3481.3103 | 1625.9532 | 169.0396 | 2537.6372 | 329.2950 |
| M20 / perf / `triton_red_fused_add_native_layer_norm_permute_0` | 10 | 1410.2217 | 1168.9048 | 750.2343 | 1384.0024 | 7.1457 |
| M23 / master / `triton_red_fused_native_layer_norm_0` | 10 | 1299.2612 | 608.3106 | 216.4579 | 1231.2822 | 248.2428 |
| M23 / perf / `triton_red_fused_native_layer_norm_0` | 10 | 1193.2013 | 354.2757 | 126.3509 | 1152.3602 | 311.6351 |
| M59 / master / `triton_red_fused_add_native_layer_norm_unsqueez_1` | 10 | 3292.9045 | 2979.8292 | 472.9505 | 1409.9265 | 714.2610 |
| M59 / master / `triton_red_fused_add_native_layer_norm_unsqueez_0` | 10 | 282.7075 | 234.8471 | 124.6654 | 246.8796 | 88.0928 |
| M59 / master / `triton_red_fused_add_native_layer_norm_unsqueez_2` | 10 | 249.8131 | 212.9148 | 122.6923 | 221.5824 | 73.0162 |
| M59 / master / `triton_poi_fused_add_div_mul_tanh_3` | 10 | 8.3399 | 3.8450 | 1.5229 | 2.7380 | 0.3844 |
| M59 / perf / `triton_red_fused_add_native_layer_norm_unsqueez_1` | 10 | 2068.0622 | 1117.9622 | 226.3560 | 847.8378 | 491.5572 |
| M59 / perf / `triton_red_fused_add_native_layer_norm_unsqueez_0` | 10 | 231.2568 | 146.1516 | 59.5384 | 207.0855 | 78.7990 |
| M59 / perf / `triton_red_fused_add_native_layer_norm_unsqueez_2` | 10 | 191.6500 | 174.1950 | 66.3248 | 156.9934 | 38.8985 |
| M59 / perf / `triton_poi_fused_add_div_mul_tanh_3` | 10 | 9.1465 | 4.5854 | 1.5396 | 2.5662 | 0.6748 |
| M67 / master / `triton_red_fused_convert_element_type_native_la_0` | 30 | 112.9277 | 4.4451 | 1.7800 | 2.8427 | 0.5927 |
| M67 / master / `triton_poi_fused_cat_repeat_view_2` | 30 | 3.0621 | 1.1253 | 0.8580 | 0.5894 | 0.2355 |
| M67 / master / `triton_poi_fused_cat_repeat_unsqueeze_1` | 10 | 3.1864 | 0.4655 | 1.5100 | 0.4668 | 0.2777 |
| M67 / master / `triton_poi_fused_cat_repeat_view_3` | 10 | 2.1905 | 0.3422 | 0.6484 | 0.5891 | 0.2504 |
| M67 / perf / `triton_red_fused_convert_element_type_native_la_0` | 30 | 4.8802 | 2.3003 | 1.4860 | 1.5742 | 0.3232 |
| M67 / perf / `triton_poi_fused_cat_repeat_view_2` | 30 | 2.4230 | 0.8511 | 0.8170 | 0.3807 | 0.1611 |
| M67 / perf / `triton_poi_fused_cat_repeat_unsqueeze_1` | 10 | 2.3944 | 0.2159 | 1.5000 | 0.4101 | 0.1756 |
| M67 / perf / `triton_poi_fused_cat_repeat_view_3` | 10 | 1.7088 | 0.2485 | 0.6859 | 0.3678 | 0.1706 |

qcv poi虽然MTE2约0.004µs/MTE3约0.001µs，仍不能称无内存成本或纯计算瓶颈；实际SIMT访存需结合获胜IR的load/store形式。full_reduction gap仅master+0.2688µs/perf+0.3160µs，相比qcv、DJW大归约、双LN、Welford286绝对差更小。PMU只能给出字段事实，优化归因由本轮源码/获胜IR报告佐证。

额外runtime task来自5个eager profile，合计70 MEMCPY_ASYNC +70 DAVID_EVENT_RECORD，合法且不计入标准耗时；下面是10次active窗口的task总时长，不能直接加进forward均值：

| profile | runtime task count | window total µs |
| --- | ---: | ---: |
| `prof_eager_zj_djw_ln256_256` | 20 | 31.374 |
| `prof_eager_zj_djw_ln256_u3_368x256` | 40 | 60.632 |
| `prof_eager_zj_djw_multi2ln_512_512` | 40 | 63.629 |
| `prof_eager_zj_v306_ln512_512` | 20 | 29.553 |
| `prof_eager_zj_v306_ln64_64` | 20 | 29.238 |

完整75项原状态与耗时（这里都是OP Total/10，表内粗flag保留原门槛）：

| model / case | master eager µs | master compiled µs | master状态 | perf compiled µs | perf状态 | master粗复测flag |
| --- | ---: | ---: | --- | ---: | --- | --- |
| M0 `layernorm` | 374.2695 | 386.3491 | PASS | 386.4533 | PASS | False |
| M1 `layernorm_large` | 373.5281 | 393.2618 | PERFORMANCE_FAIL | 389.5872 | PASS | False |
| M2 `batchnorm` | 10.2862 | 5.5628 | PASS | 5.0232 | PASS | False |
| M3 `batchnorm_large` | 12.6449 | 11.4487 | PASS | 10.3587 | PASS | False |
| M4 `groupnorm` | 7.0695 | 14.1406 | PERFORMANCE_FAIL | 7.0659 | PASS | False |
| M5 `groupnorm_large` | 6.0084 | 8.2253 | PERFORMANCE_FAIL | 4.8894 | PASS | False |
| M6 `instancenorm` | 19.3033 | 14.8819 | PASS | 8.7605 | PASS | False |
| M7 `instancenorm_large` | 14.6384 | 5.9127 | PASS | 5.1770 | PASS | False |
| M8 `full_reduction` | 2.9375 | 3.2063 | PERFORMANCE_FAIL | 3.2288 | PERFORMANCE_FAIL | False |
| M9 `tail_block` | 374.7277 | 499.7289 | PERFORMANCE_FAIL | 465.3963 | PERFORMANCE_FAIL | False |
| M10 `modelA_286x64x1024` | 1654.7814 | 1309.7796 | PASS | 1119.1397 | PASS | False |
| M11 `modelA_bs18_18x64x1024` | 34.9498 | 46.7540 | PERFORMANCE_FAIL | 47.5670 | PERFORMANCE_FAIL | False |
| M12 `modelA_bs36_36x64x1024` | 183.1263 | 115.7348 | PASS | 101.6313 | PASS | False |
| M13 `modelA_bs72_72x64x1024` | 417.9373 | 215.0532 | PASS | 209.5844 | PASS | False |
| M14 `modelA_bs143_143x64x1024` | 835.5401 | 614.5035 | PASS | 542.9406 | PASS | False |
| M15 `modelE1_381x80x640` | 1885.0831 | 1478.2700 | PASS | 1612.3172 | PASS | False |
| M16 `modelE1_bs24_24x80x640` | 90.1421 | 90.9480 | PASS | 95.8785 | PERFORMANCE_FAIL | False |
| M17 `modelE1_bs48_48x80x640` | 238.5706 | 172.3851 | PASS | 217.0226 | PASS | False |
| M18 `modelE1_bs96_96x80x640` | 478.2029 | 419.9529 | PASS | 474.0363 | PASS | False |
| M19 `modelE1_bs190_190x80x640` | 948.3122 | 833.3243 | PASS | 918.4485 | PASS | False |
| M20 `qcv3_dual_reduction_512x80x640` | 6953.7645 | 8318.8844 | PERFORMANCE_FAIL | 8400.4605 | PERFORMANCE_FAIL | False |
| M21 `qcv3_hotspot_17000x512` | 791.7351 | 880.0348 | PERFORMANCE_FAIL | 833.1638 | PERFORMANCE_FAIL | False |
| M22 `qcv3_hotspot_2192x512` | 82.2817 | 113.8820 | PERFORMANCE_FAIL | 105.3303 | PERFORMANCE_FAIL | False |
| M23 `welford_286x64x1024` | 833.5460 | 1299.2612 | PERFORMANCE_FAIL | 1193.2013 | PERFORMANCE_FAIL | False |
| M24 `cvr_stack_61x40x1536` | 37.4949 | 71.6988 | PERFORMANCE_FAIL | 60.9493 | PASS | False |
| M25 `cvr_stack_54x40x1536` | 33.4854 | 52.2836 | PERFORMANCE_FAIL | 35.9254 | PERFORMANCE_FAIL | False |
| M26 `cvr_stack_92x40x1536` | 55.1528 | 110.5897 | PERFORMANCE_FAIL | 81.6060 | PERFORMANCE_FAIL | False |
| M27 `cvr_add_permute_61x16x1024` | 41.8491 | 41.3382 | PASS | 32.8651 | PASS | False |
| M28 `cvr_add_permute_61x8x1024` | 27.4756 | 26.2275 | PASS | 20.6800 | PASS | False |
| M29 `cvr_add_permute_54x16x1024` | 38.6335 | 38.7104 | PASS | 23.2212 | PASS | False |
| M30 `cvr_add_permute_54x8x1024` | 26.3802 | 21.4004 | PASS | 13.3444 | PASS | False |
| M31 `cvr_add_permute_92x16x1024` | 57.1122 | 82.3415 | PERFORMANCE_FAIL | 63.9541 | PERFORMANCE_FAIL | False |
| M32 `cvr_add_permute_92x8x1024` | 35.3646 | 50.3120 | PERFORMANCE_FAIL | 42.9830 | PERFORMANCE_FAIL | False |
| M33 `union_ln_mm_23x768` | 15.3456 | 13.6758 | PASS | 13.3272 | PASS | False |
| M34 `union_residual_ln1_23x1x768` | 11.1867 | 6.8587 | PASS | 6.7599 | PASS | False |
| M35 `union_residual_ln1_115x1x768` | 15.9637 | 10.6522 | PASS | 10.0594 | PASS | False |
| M36 `union_residual_ln2_23x1x768` | 16.9535 | 6.9971 | PASS | 6.3834 | PASS | False |
| M37 `union_residual_ln2_115x1x768` | 26.3267 | 10.7411 | PASS | 9.8707 | PASS | False |
| M38 `zj_v306_ln256_744x256` | 16.8027 | 27.7292 | PERFORMANCE_FAIL | 20.7126 | PERFORMANCE_FAIL | False |
| M39 `zj_v306_ln512_2461x512` | 44.8340 | 68.5638 | PERFORMANCE_FAIL | 62.3069 | PERFORMANCE_FAIL | False |
| M40 `zj_v306_multi2ln_64_2461x8x64` | 908.8204 | 1470.1491 | PERFORMANCE_FAIL | 1282.9093 | PERFORMANCE_FAIL | False |
| M41 `zj_v306_multi2ln_64_5856x1x64` | 281.3377 | 391.2992 | PERFORMANCE_FAIL | 307.8197 | PERFORMANCE_FAIL | False |
| M42 `zj_v306_ln512_512` | 527.1685 | 128.0201 | PASS | 118.4454 | PASS | False |
| M43 `zj_v306_multi2ln_32_744x8x32` | 284.4391 | 565.4682 | PERFORMANCE_FAIL | 435.1792 | PERFORMANCE_FAIL | False |
| M44 `zj_v306_ln64_5856x64` | 130.5850 | 191.1223 | PERFORMANCE_FAIL | 149.3245 | PERFORMANCE_FAIL | False |
| M45 `zj_v306_ln64_64` | 1445.6568 | 313.1509 | PASS | 301.5338 | PASS | False |
| M46 `zj_v306_multi3ln_64_61x64x64` | 607.8048 | 940.4714 | PERFORMANCE_FAIL | 743.0645 | PASS | False |
| M47 `zj_v306_multi2ln_64_61x64` | 11.5474 | 9.6726 | PASS | 9.4202 | PASS | False |
| M48 `zj_v316fr_ln256_1216x256` | 24.3232 | 35.7565 | PERFORMANCE_FAIL | 32.8968 | PERFORMANCE_FAIL | False |
| M49 `zj_v316fr_multi2ln_64_5184x1x64` | 250.9239 | 341.7973 | PERFORMANCE_FAIL | 460.0662 | PERFORMANCE_FAIL | False |
| M50 `zj_v316fr_multi2ln_32_1216x8x32` | 470.7915 | 732.2336 | PERFORMANCE_FAIL | 565.5128 | PERFORMANCE_FAIL | False |
| M51 `zj_v316fr_ln512_4854x512` | 82.8954 | 145.4763 | PERFORMANCE_FAIL | 119.2612 | PERFORMANCE_FAIL | False |
| M52 `zj_v316fr_ln64_5184x64` | 106.3924 | 164.2042 | PERFORMANCE_FAIL | 123.9523 | PERFORMANCE_FAIL | False |
| M53 `zj_v316fr_multi2ln_64_4854x8x64` | 4401.4607 | 2678.2682 | PASS | 2268.9011 | PERFORMANCE_FAIL | False |
| M54 `zj_v316fr_multi3ln_64_54x64x64` | 534.6367 | 724.1669 | PERFORMANCE_FAIL | 634.2094 | PERFORMANCE_FAIL | False |
| M55 `zj_v316fr_multi3ln_64_54x64` | 17.8552 | 12.5851 | PASS | 12.5700 | PASS | False |
| M56 `zj_djw_multi2ln_32_32` | 156.8800 | 256.6157 | PERFORMANCE_FAIL | 204.2261 | PERFORMANCE_FAIL | False |
| M57 `zj_djw_multi2ln_64_1` | 97.2580 | 93.7128 | PASS | 80.9533 | PASS | False |
| M58 `zj_djw_multi2ln_64_1_1` | 60.1490 | 69.6059 | PERFORMANCE_FAIL | 60.7535 | PASS | False |
| M59 `zj_djw_multi3ln_64_6505` | 1895.9442 | 3833.7650 | PERFORMANCE_FAIL | 2500.1155 | PERFORMANCE_FAIL | True |
| M60 `zj_djw_multi2ln_64_64` | 95.3451 | 139.3905 | PERFORMANCE_FAIL | 92.0740 | PASS | False |
| M61 `zj_djw_ln256_256` | 78.4150 | 23.7493 | PASS | 22.6975 | PASS | False |
| M62 `zj_djw_ln256_u3_368x256` | 52.9579 | 18.6423 | PASS | 16.3766 | PASS | False |
| M63 `zj_djw_multi5ln_32_32` | 255.5582 | 420.9893 | PERFORMANCE_FAIL | 301.2463 | PERFORMANCE_FAIL | False |
| M64 `zj_djw_ln512_u0_92x512` | 6.4962 | 6.9627 | PERFORMANCE_FAIL | 6.6558 | PASS | False |
| M65 `zj_djw_ln64_u24_368x64` | 11.1928 | 15.1990 | PERFORMANCE_FAIL | 13.0983 | PERFORMANCE_FAIL | False |
| M66 `zj_djw_ln256_u3_368x256_1` | 11.1953 | 15.6252 | PERFORMANCE_FAIL | 13.0810 | PERFORMANCE_FAIL | False |
| M67 `zj_djw_multi3ln_64_64` | 64.3273 | 353.3465 | PERFORMANCE_FAIL | 26.0129 | PASS | True |
| M68 `zj_djw_multi3ln_32_32` | 52.6632 | 88.3938 | PERFORMANCE_FAIL | 63.4418 | PERFORMANCE_FAIL | False |
| M69 `zj_djw_multi2ln_512_512` | 124.3086 | 34.8804 | PASS | 35.5904 | PASS | False |
| M70 `zj_djw_multi4ln_32_32` | 201.4473 | 397.0491 | PERFORMANCE_FAIL | 204.4469 | PASS | False |
| M71 `zj_djw_multi4ln_64_64` | 69.2735 | 64.0460 | PASS | 59.3379 | PASS | False |
| M72 `zj_djw_multi2ln_512_u0_92x512` | 17.5884 | 22.4601 | PERFORMANCE_FAIL | 19.3985 | PERFORMANCE_FAIL | False |
| M73 `zj_djw_multi3ln_64_64_1` | 39.1823 | 20.5787 | PASS | 19.5375 | PASS | False |
| M74 `zj_djw_multi4ln_64_1` | 237.4450 | 359.4805 | PERFORMANCE_FAIL | 247.2236 | PERFORMANCE_FAIL | False |

可复查产物：pmu-master6-complete75.json（外部证据：`<task>/pmu-master6-complete75.json:1`）、master6-configs-complete75.json（外部证据：`<task>/master6-configs-complete75.json:1`）、master6-state-complete75.json（外部证据：`<task>/master6-state-complete75.json:1`）、master6-duration-groups-complete75.json（外部证据：`<task>/master6-duration-groups-complete75.json:1`）、pmu-master6-runtime-complete75.json（外部证据：`<task>/pmu-master6-runtime-complete75.json:1`）、master6-eager-window-comparison-complete75.json（外部证据：`<task>/master6-eager-window-comparison-complete75.json:1`）。最终case结果取自 master case_reports（外部证据：`<task>/evidence/runs/<master-run>/case_reports.json:1`）。本报告未修改标准测试脚本、根任务summary.json/comparison.csv或源码。
