# 精度结果快照：2026-12-03T07:12:59Z-final34

本文件保存两版 34 项代表精度的最终结果。
快照覆盖计划为每版固定 10 项和集成 24 项，共 34 项；集成类别 21 个。
名义 dtype 为 FP32 12 项、FP16 22 项，没有 BF16。原 75 项中另外 41 项未纳入这组精度代表集。
精度 FAIL 表示 compiled/eager 输出没有满足既定容差；编译 FAIL 和执行异常没有完成数值比较。
各项状态与误差详见 [accuracy.csv](accuracy.csv)，性能结果及当前进度见同目录文件。

| 版本 | 已报告结果/34 | PASS | 精度 FAIL | 编译 FAIL | 执行异常 | 未测 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| master-pr50830 | 34 | 25 | 9 | 0 | 0 | 0 |
| perf-welford-dev | 34 | 25 | 9 | 0 | 0 | 0 |

master 源为 `c8e136c96e2de5c7ce798f6fd169178552d9040e`；
perf/welford-dev 源为 `aae6b0753df1070c5d5ec432ca533ba3322bfbab`，实际已测提交另存于 CSV。
两版使用同一物理 NPU 6、目标 Docker 和 pta_213_case conda 环境，串行执行。
比较器 SHA：`cd33dfcb2a4fd4125aaf15d8218304129fde2ce8ffa0e1f46748d8b9570b09bd`。
该 SHA 的同容器 CPU smoke-v2 核验通过；NPU 用例覆盖按本表逐项计算。

FP32 非 tail 输出使用 rtol=1e-4、atol=1e-5。FP16 输出按实际输出 dtype 读取当前 Torch 默认容差，
本快照为 rtol=1e-3、atol=1e-5。整数/bool 在原 dtype 上精确 eq，容差 0/0；
compiled/eager tensor dtype 必须相同，非有限值必须为零。
tail 的 compiled/eager 比较及 CPU FP64 分块参考均使用 rtol=1e-3、atol=5e-3。
每个元素按绝对与相对容差共同判定，最大绝对误差单独不足以决定 PASS。

ModelA 仅精度测试将未初始化的第一输入填充为 normal_(0,0.1)、全局 seed0，
原 shape/stride 保留，结果带输入修改标记。其余非 zj 输入使用全局 seed0。
zj 输入构造默认用专用 generator seed42；创建失败才回退全局 seed0，报告未记录是否回退。

| 用例 | 名义 dtype | master+PR | perf/welford-dev |
| --- | --- | --- | --- |
| layernorm | torch.float32 | PASS | PASS |
| layernorm_large | torch.float32 | PASS | PASS |
| batchnorm | torch.float32 | PASS | PASS |
| batchnorm_large | torch.float32 | PASS | PASS |
| groupnorm | torch.float32 | PASS | PASS |
| groupnorm_large | torch.float32 | PASS | PASS |
| instancenorm | torch.float32 | PASS | PASS |
| instancenorm_large | torch.float32 | PASS | PASS |
| full_reduction | torch.float32 | PASS | PASS |
| tail_block | torch.float32 | PASS | PASS |
| modelA_bs18_18x64x1024 | torch.float32 | PASS | PASS |
| modelE1_bs24_24x80x640 | torch.float16 | PASS | PASS |
| qcv3_dual_reduction_512x80x640 | torch.float16 | 精度 FAIL | 精度 FAIL |
| qcv3_hotspot_2192x512 | torch.float16 | 精度 FAIL | 精度 FAIL |
| welford_286x64x1024 | torch.float32 | PASS | PASS |
| cvr_stack_54x40x1536 | torch.float16 | PASS | PASS |
| cvr_add_permute_54x8x1024 | torch.float16 | PASS | PASS |
| union_ln_mm_23x768 | torch.float16 | 精度 FAIL | 精度 FAIL |
| union_residual_ln1_23x1x768 | torch.float16 | 精度 FAIL | 精度 FAIL |
| union_residual_ln2_23x1x768 | torch.float16 | 精度 FAIL | 精度 FAIL |
| zj_v306_ln256_744x256 | torch.float16 | PASS | PASS |
| zj_v306_ln512_512 | torch.float16 | 精度 FAIL | 精度 FAIL |
| zj_v306_multi2ln_32_744x8x32 | torch.float16 | PASS | PASS |
| zj_v306_multi2ln_64_61x64 | torch.float16 | PASS | PASS |
| zj_v316fr_multi3ln_64_54x64 | torch.float16 | PASS | PASS |
| zj_djw_multi2ln_64_1 | torch.float16 | 精度 FAIL | 精度 FAIL |
| zj_djw_multi2ln_64_64 | torch.float16 | PASS | PASS |
| zj_djw_multi5ln_32_32 | torch.float16 | PASS | PASS |
| zj_djw_ln64_u24_368x64 | torch.float16 | PASS | PASS |
| zj_djw_multi3ln_32_32 | torch.float16 | PASS | PASS |
| zj_djw_multi2ln_512_512 | torch.float16 | 精度 FAIL | 精度 FAIL |
| zj_djw_multi4ln_32_32 | torch.float16 | PASS | PASS |
| zj_djw_multi4ln_64_64 | torch.float16 | PASS | PASS |
| zj_djw_multi3ln_64_64_1 | torch.float16 | 精度 FAIL | 精度 FAIL |

两版均完成 34 项唯一 collection/call/数值报告，源码及物理设备映射一致；
没有编译失败、执行异常、未测项或证据不一致。两版 9 项精度失败的用例集合相同。
每版有 141 条 compiled/eager tensor 输出，包括 50 条 INT64/INT32 输出；
所有整数输出按原 dtype 精确比较通过，全部 tensor dtype 相同且非有限值为零。
4 项原 fullgraph 用例均成功编译；其中数值失败仍按精度 FAIL 记录。

## 已观察到的失败输出

| 版本/用例 | 输出路径/分支 | 实际 dtype | rtol/atol | 失配/元素数 | 最大绝对误差 | 非有限数 |
| --- | --- | --- | --- | --- | --- | --- |
| master-pr50830/qcv3_dual_reduction_512x80x640 | compiled_vs_eager.outputs[0]: second LN output | torch.float16 | 0.001/1e-05 | 12452199/335544320 | 0.03125 | 0 |
| master-pr50830/qcv3_dual_reduction_512x80x640 | compiled_vs_eager.outputs[1]: first LN mean | torch.float32 | 0.0001/1e-05 | 1801/40960 | 2.3243948817253113e-05 | 0 |
| master-pr50830/qcv3_hotspot_2192x512 | compiled_vs_eager.outputs[1]: second LN output | torch.float16 | 0.001/1e-05 | 787/17956864 | 0.0078125 | 0 |
| master-pr50830/union_ln_mm_23x768 | compiled_vs_eager.outputs[0]: MM result after LN | torch.float16 | 0.001/1e-05 | 36/17664 | 0.25 | 0 |
| master-pr50830/union_residual_ln1_23x1x768 | compiled_vs_eager.outputs[0]: LN output | torch.float16 | 0.001/1e-05 | 10427/188416 | 0.0078125 | 0 |
| master-pr50830/union_residual_ln1_23x1x768 | compiled_vs_eager.outputs[1]: LN mean | torch.float32 | 0.0001/1e-05 | 1/23 | 1.3807788491249084e-05 | 0 |
| master-pr50830/union_residual_ln2_23x1x768 | compiled_vs_eager.outputs[0]: LN output | torch.float16 | 0.001/1e-05 | 12995/188416 | 0.0078125 | 0 |
| master-pr50830/union_residual_ln2_23x1x768 | compiled_vs_eager.outputs[1]: LN mean | torch.float32 | 0.0001/1e-05 | 2/23 | 2.1930783987045288e-05 | 0 |
| master-pr50830/zj_v306_ln512_512 | compiled_vs_eager.outputs[0]: pre-LN add/div/tanh/mul result | torch.float16 | 0.001/1e-05 | 952429/20160512 | 0.001953125 | 0 |
| master-pr50830/zj_v306_ln512_512 | compiled_vs_eager.outputs[1]: LN output | torch.float16 | 0.001/1e-05 | 1085103/20160512 | 0.00390625 | 0 |
| master-pr50830/zj_djw_multi2ln_64_1 | compiled_vs_eager.outputs[3]: cat of original inputs | torch.float16 | 0.001/1e-05 | 6/43608 | 0.1112060546875 | 0 |
| master-pr50830/zj_djw_multi2ln_512_512 | compiled_vs_eager.outputs[0]: first pre-LN add/div/tanh/mul result | torch.float16 | 0.001/1e-05 | 48120/1015808 | 0.001953125 | 0 |
| master-pr50830/zj_djw_multi2ln_512_512 | compiled_vs_eager.outputs[1]: first LN output | torch.float16 | 0.001/1e-05 | 54844/1015808 | 0.0029296875 | 0 |
| master-pr50830/zj_djw_multi2ln_512_512 | compiled_vs_eager.outputs[2]: second pre-LN add/div/tanh/mul result | torch.float16 | 0.001/1e-05 | 154992/3276800 | 0.001953125 | 0 |
| master-pr50830/zj_djw_multi2ln_512_512 | compiled_vs_eager.outputs[3]: second LN output | torch.float16 | 0.001/1e-05 | 173494/3276800 | 0.001953125 | 0 |
| master-pr50830/zj_djw_multi3ln_64_64_1 | compiled_vs_eager.outputs[0]: first LN output | torch.float16 | 0.001/1e-05 | 18447/753664 | 0.001953125 | 0 |
| master-pr50830/zj_djw_multi3ln_64_64_1 | compiled_vs_eager.outputs[1]: second LN output | torch.float16 | 0.001/1e-05 | 19289/753664 | 0.001953125 | 0 |
| master-pr50830/zj_djw_multi3ln_64_64_1 | compiled_vs_eager.outputs[2]: third LN output | torch.float16 | 0.001/1e-05 | 19080/753664 | 0.001953125 | 0 |
| master-pr50830/zj_djw_multi3ln_64_64_1 | compiled_vs_eager.outputs[3]: cat including LN outputs | torch.float16 | 0.001/1e-05 | 56816/3319544 | 0.001953125 | 0 |
| perf-welford-dev/qcv3_dual_reduction_512x80x640 | compiled_vs_eager.outputs[0]: second LN output | torch.float16 | 0.001/1e-05 | 12452147/335544320 | 0.03125 | 0 |
| perf-welford-dev/qcv3_dual_reduction_512x80x640 | compiled_vs_eager.outputs[1]: first LN mean | torch.float32 | 0.0001/1e-05 | 1801/40960 | 2.3247674107551575e-05 | 0 |
| perf-welford-dev/qcv3_hotspot_2192x512 | compiled_vs_eager.outputs[1]: second LN output | torch.float16 | 0.001/1e-05 | 787/17956864 | 0.0078125 | 0 |
| perf-welford-dev/union_ln_mm_23x768 | compiled_vs_eager.outputs[0]: MM result after LN | torch.float16 | 0.001/1e-05 | 31/17664 | 0.25 | 0 |
| perf-welford-dev/union_residual_ln1_23x1x768 | compiled_vs_eager.outputs[0]: LN output | torch.float16 | 0.001/1e-05 | 10427/188416 | 0.0078125 | 0 |
| perf-welford-dev/union_residual_ln1_23x1x768 | compiled_vs_eager.outputs[1]: LN mean | torch.float32 | 0.0001/1e-05 | 1/23 | 1.3807788491249084e-05 | 0 |
| perf-welford-dev/union_residual_ln2_23x1x768 | compiled_vs_eager.outputs[0]: LN output | torch.float16 | 0.001/1e-05 | 12995/188416 | 0.0078125 | 0 |
| perf-welford-dev/union_residual_ln2_23x1x768 | compiled_vs_eager.outputs[1]: LN mean | torch.float32 | 0.0001/1e-05 | 2/23 | 2.1930783987045288e-05 | 0 |
| perf-welford-dev/zj_v306_ln512_512 | compiled_vs_eager.outputs[0]: pre-LN add/div/tanh/mul result | torch.float16 | 0.001/1e-05 | 952429/20160512 | 0.001953125 | 0 |
| perf-welford-dev/zj_v306_ln512_512 | compiled_vs_eager.outputs[1]: LN output | torch.float16 | 0.001/1e-05 | 1085111/20160512 | 0.00390625 | 0 |
| perf-welford-dev/zj_djw_multi2ln_64_1 | compiled_vs_eager.outputs[3]: cat of original inputs | torch.float16 | 0.001/1e-05 | 24/43608 | 0.3779296875 | 0 |
| perf-welford-dev/zj_djw_multi2ln_512_512 | compiled_vs_eager.outputs[0]: first pre-LN add/div/tanh/mul result | torch.float16 | 0.001/1e-05 | 48120/1015808 | 0.001953125 | 0 |
| perf-welford-dev/zj_djw_multi2ln_512_512 | compiled_vs_eager.outputs[1]: first LN output | torch.float16 | 0.001/1e-05 | 54844/1015808 | 0.0029296875 | 0 |
| perf-welford-dev/zj_djw_multi2ln_512_512 | compiled_vs_eager.outputs[2]: second pre-LN add/div/tanh/mul result | torch.float16 | 0.001/1e-05 | 154992/3276800 | 0.001953125 | 0 |
| perf-welford-dev/zj_djw_multi2ln_512_512 | compiled_vs_eager.outputs[3]: second LN output | torch.float16 | 0.001/1e-05 | 173494/3276800 | 0.001953125 | 0 |
| perf-welford-dev/zj_djw_multi3ln_64_64_1 | compiled_vs_eager.outputs[0]: first LN output | torch.float16 | 0.001/1e-05 | 18447/753664 | 0.001953125 | 0 |
| perf-welford-dev/zj_djw_multi3ln_64_64_1 | compiled_vs_eager.outputs[1]: second LN output | torch.float16 | 0.001/1e-05 | 19289/753664 | 0.001953125 | 0 |
| perf-welford-dev/zj_djw_multi3ln_64_64_1 | compiled_vs_eager.outputs[2]: third LN output | torch.float16 | 0.001/1e-05 | 19080/753664 | 0.001953125 | 0 |
| perf-welford-dev/zj_djw_multi3ln_64_64_1 | compiled_vs_eager.outputs[3]: cat including LN outputs | torch.float16 | 0.001/1e-05 | 56816/3319544 | 0.001953125 | 0 |

qcv3 dual 的输出 0 为第二层 LN 最终结果，输出 1/2 是第一层 LN 的 mean/rstd；
hotspot 返回第一层与第二层 LN 输出。
zj_v306_ln512_512 返回 LN 前 add/div/tanh/mul 结果和 LN 输出。
本快照中该项两条路径都失败，返回的 LN 前结果已经有差异。
union_ln_mm 仅返回最终 MM 结果，当前数值报告不能单独分离 LN 与 MM 的贡献。
两版的 zj_djw_multi2ln_64_1 仅原输入拼接路径 outputs[3] 失败；
该项两条 LN 输出及所有 INT64/INT32 输出通过，fullgraph 已成功编译。
原输入为连续 FP16 (92,410) 与 (92,64)，cat 返回结果为 43,608 个元素。
master 失配 6 个、最大绝对误差 0.1112060546875；
perf/welford-dev 失配 24 个、最大绝对误差 0.3779296875。
这是原输入 cat 返回路径的数值失败，不能据此归因于 Welford 归约。
分支名称来自 [原 forward 返回顺序](../../scripts/tests/welford/test_welford_norm_ori.py#L561)
、[zj LN 前点算子路径](../../scripts/tests/welford/test_welford_norm_ori.py#L922)
及 [原输入 cat](../../scripts/tests/welford/test_welford_norm_ori.py#L1530)。
差异原因需结合源码和生成代码进一步核对；本表只保留已测事实。

## tail_block CPU FP64 参考

master-pr50830：PASS。

- compiled_vs_eager.outputs[0]：max_abs_error=0.0008241534233093262，mismatched=0，nonfinite=0。
- fp64_reference.eager：max_abs_error=0.0005602433758780112，mismatched=0，nonfinite=0。
- fp64_reference.compiled：max_abs_error=0.0005821477072618098，mismatched=0，nonfinite=0。

perf-welford-dev：PASS。

- compiled_vs_eager.outputs[0]：max_abs_error=0.0008241534233093262，mismatched=0，nonfinite=0。
- fp64_reference.eager：max_abs_error=0.0005602433758780112，mismatched=0，nonfinite=0。
- fp64_reference.compiled：max_abs_error=0.0005821477072618098，mismatched=0，nonfinite=0。

该参考先将输入/权重/偏置移至 CPU，再逐块转换 FP64 计算，保留完整 67,100,672 元素。
当前 master 为 c8e136c9；旧快照 tail FAIL 不代入此结果。
全量原始 accuracy JSON、日志、trace、IR 和运行信息保存在项目外；本目录仅保存去敏派生结果。
