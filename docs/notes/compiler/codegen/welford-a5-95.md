---
title: A5 Inductor Welford 优化与 85 例验收
---

# A5 Inductor Welford 优化与 85 例验收

2026-12-16 选定[性能分支][branch]的 [d5c75238ea][tip] 作为验收版本。
从[回退 PR 51565 后的基线][base]起，共保留 7 个独立提交。保留了 PR 51564 的整块优化。

**验收前的结论**　原始 85 例中有 16 例低于 eager 的 95%。前 6 项优化合入后，
16 例定向测试有 15 例通过，余下 1 例出现 eager 漏采。第 7 项合入后定向测了 5 例，
包括该漏采例，5 例都通过。当前仍需独立运行完整的 85 例，不能用两轮定向测试拼出全量通过率。

性能脚本只检查耗时。额外的数值对照中 15/16 例通过，`tail_block` 在基线和验收版本
均未通过严格的 FP32 检查。下文给出同一批输入与 FP64 的对照。

## 改动及直接证据

时间单位均为 µs。下表用于定位每个提交解决的具体问题，各阶段耗时不能相加推算最终收益。

| 提交 | 改动 | 证据 |
| --- | --- | --- |
| [ef79a52d42][c1] | [单程序全归约共享计数][full] | 8192 个元素分 8 次处理，循环的第三个向量状态变为标量 |
| [5ea0f2514d][c2] | [将逐点计算的循环对齐到 Welford 归约域][view] | GroupNorm 从两个核合为一个 |
| [d29ce64069][c3] | [重排前折叠可合并的连续维][fold] | QCV3 双 LayerNorm 从三个核降为两个 |
| [a7ffb5c00e][c4] | [宽归约候选用交错事件计时选块][timing] | modelA 定向对照从 43.028 降至 30.411 |
| [3bbcef6d03][c5] | [在原有候选之外补充整除块][divisors] | InstanceNorm 从 16×256 改为 2×6400 |
| [efcbbd9a9b][c6] | [对非对齐列向量跨行复用加载][preload] | 374×5036 的参数拷贝移到行循环前 |
| [d5c75238ea][tip] | [对齐宽度也允许整行预加载][aligned] | 1216×8192 从 21.814 降至 17.583 |

整除候选能让已有的整块分支在更多静态形状上生效。仅化简非整除路径的
`promote_to_tensor` 表达式，早期对照未见对应的后端 IR 改变，未保留该实验。
另外试过为整行预加载增加相邻的对齐行数。5184 行在固定候选对照中可受益，
实际调优却选中 4×4096，整次 forward 达 296.365 µs，同轮 eager 为 96.872 µs。
没有证据证明新增行数稳定改善调优结果，该改动也未进入验收分支。

底层编译器在 4226、5036 列的独立输入上可复现 SIGSEGV。
[BiShengIR 复现和开关对照][issue] 记录了 12 次编译结果。当前仅对预加载候选关闭展平，
底层故障仍需编译器侧分析。

## 16 个原始慢例

表中各列为同一批次的 **eager 耗时 ÷ Inductor 耗时 × 100%**，越高越好。
基线取自 `result_revert_51565/perf_summary.csv`，物理卡 5。
两轮定向测试在物理卡 2 进行。“—”表示本轮没有测试该项。
各批次的负载和调优结果有差异，跨批次的比值变化包含这些因素。

| 用例简称 | 基线 | 定向 16 例 efcbbd9a9b | 定向 5 例 d5c75238ea |
| --- | ---: | ---: | ---: |
| `groupnorm` | 59.17% | 114.20% | — |
| `groupnorm_large` | 81.31% | 121.59% | — |
| `instancenorm` | 75.40% | 244.90% | — |
| `full_reduction` | 79.59% | 103.03% | — |
| `tail_block` | 74.72% | 97.96% | — |
| `modelA_bs18_18x64x1024` | 74.45% | 154.84% | — |
| `qcv3_dual_reduction_512x80x640` | 83.25% | 127.81% | — |
| `zj_v306_multi2ln_64_5856x1x64` | 89.34% | 100.45% | 100.93% |
| `zj_v316fr_ln256_1216x256` | 83.27% | 110.12% | 138.79% |
| `zj_v316fr_ln512_4854x512` | 92.05% | 97.73% | 105.20% |
| `zj_v316fr_ln64_5184x64` | 83.51% | 95.31% | 96.06% |
| `zj_djw_multi3ln_64_64_1` | 25.62% | 164.40% | — |
| `M374_N5036` | 57.78% | 102.46% | — |
| `M384_N5036` | 55.79% | 94.53% | 106.14% |
| `M361_N4924` | 56.53% | 104.65% | — |
| `M199_N4226` | 68.34% | 102.02% | — |

`M384_N5036` 在第一轮为 7.212 µs，同轮 eager 的 `Count` 只有 9，脚本仍按 10 次除，
得到 6.818 µs 和 94.53%。第二轮两边各采到 10 次，为 7.176 µs 和 7.616 µs。
保留第一轮原始失败，不补样、不改分母。5184 行的 95.31% 和 96.06% 均接近阈值，尤其需要关注波动。

## 额外数值对照

每例重置随机种子 42，同一份脚本生成的输入分别执行 eager 和 `torch.compile`，
核对输出结构、形状、类型，再用 `torch.isclose` 逐元素比较。基础 5 例的 `rtol` 和 `atol`
都取 1e-5，集成 FP16 取 1e-2，集成 FP32 取 1e-3，QCV3 双归约取 5e-2。
误差阈值参考[基础用例][basic]和[集成用例][int]的数值检查。原始性能脚本和性能阈值保持不变。

`tail_block` 在 FP32 下用 10000 附近的输入做长度为 8191 的 LayerNorm。
每次比较均有 67,100,672 个元素。基线相对 eager 超差 19,302,261 个，
验收版本超差 19,991,405 个。再将同一份输入、权重与偏置转到 CPU FP64，
用相同的 epsilon 运行 `torch.nn.functional.layer_norm` 作为参考。

| 实现 | 最大绝对误差 | 平均绝对误差 | 绝对误差超过 1e-4 的元素数 |
| --- | ---: | ---: | ---: |
| eager | 5.82710e-4 | 2.89819e-5 | 3,159,038 |
| 基线 | 5.61997e-4 | 2.89163e-5 | 3,138,823 |
| 验收版本 | 5.58237e-4 | 2.97710e-5 | 3,400,870 |

归约子块从 1024 变为 8191，浮点求和顺序随之改变。验收版本相对 FP64 的最大绝对误差略降，
平均绝对误差比基线增加约 2.96%。因此此例仍有明确的数值风险。

## 验收口径与复现

使用[原始性能脚本][perf]，SHA-256 为
`f5a62b9714d29cf792c22c1bfe503e9fbdb7b880f3a3c61ada4494b9e40ab36c`。
脚本开启 Welford 并关闭 LayerNorm V4。每个 forward 的设备耗时为
`op_statistic.csv` 中全部算子 `Total Time(us)` 之和除以 10，
另用 `kernel_details.csv` 核对次数、流和总时长。多核用例累加整个 forward。
候选选择使用的 Event 时间不参与验收。

目标为比值至少 95%。[脚本断言][cmp]要求 Inductor 耗时不超过 eager 的 1.05 倍，
相当于比值至少 95.238095%。分别统计这两个条件，保留采样不完整和异常结果。

A5 容器使用 `pta_213_case`，Python 3.11.15、PyTorch 2.13.0+cpu、
torch_npu 2.13.0.dev20261129、Triton 3.6.0、CANN 9.2.0。物理 2 映射到逻辑 0，
设备为 Ascend950PR_9579，56 个向量核。启动时该卡有其他负载。
在工作目录以独立的 `torch_npu/_inductor` 覆盖层加载待测提交，其余模块使用已安装版本。
启动前核对 `choices`、`codegen.triton` 和 `runtime.triton_heuristics` 的实际加载路径。

在已激活该环境、确认设备可用并准备好覆盖层的任务目录中，使用以下方式启动全量。
`autotune_tiling.py` 与原始脚本在任务目录中，每次运行使用新的结果目录。

```bash
root=$PWD
export PYTHONPATH="$root/final:$root:$PYTHONPATH"
export ASCEND_RT_VISIBLE_DEVICES=2 WELFORD_COLLECT_TTADAPTER=1
export TORCHINDUCTOR_COMPILE_THREADS=8 OMP_NUM_THREADS=4
run=$(mktemp -d "$root/acceptance-XXXXXX")
cp test_welford_norm_perf_npu.py "$run/"
cd "$run"
mkdir tmp
export TMPDIR="$PWD/tmp"
python -m pytest -s -v --tb=short --disable-warnings test_welford_norm_perf_npu.py
```

已单独运行掩码生成、Welford 适用条件、视图融合、行向量加载和调优候选共 14 项回归，全部通过。

[branch]: https://gitcode.com/luqichao/pytorch_new/tree/perf/welford-npu-95
[base]: https://gitcode.com/luqichao/pytorch_new/commit/06654998ae524e93ee970861815123e6712de31a
[c1]: https://gitcode.com/luqichao/pytorch_new/commit/ef79a52d426b241d3317e85401dd650782505c6f
[c2]: https://gitcode.com/luqichao/pytorch_new/commit/5ea0f2514d16f3a346d152316f20175eae4b67a8
[c3]: https://gitcode.com/luqichao/pytorch_new/commit/d29ce64069543edd842b402363297c5d70eb5056
[c4]: https://gitcode.com/luqichao/pytorch_new/commit/a7ffb5c00e7f80e4cf1724b2cacd5ea460a515ef
[c5]: https://gitcode.com/luqichao/pytorch_new/commit/3bbcef6d03ef4d1c41fa48db706b41a1ff4bfbc9
[c6]: https://gitcode.com/luqichao/pytorch_new/commit/efcbbd9a9b2652ce528106229236625506a7317f
[tip]: https://gitcode.com/luqichao/pytorch_new/commit/d5c75238eaff07316d441b18dbeeef154bc40115
[issue]: ../../../issue-logs/codegen/welford-a5-bishengir-flatten.html
[full]: welford-a5-full-reduction.html
[perf]: https://github.com/limbochao/torch-learn/blob/2795a0c5/scripts/tests/welford/test_welford_norm_perf_npu.py
[cmp]: https://github.com/limbochao/torch-learn/blob/2795a0c5/scripts/tests/welford/test_welford_norm_perf_npu.py#L400
[view]: welford-a5-view.html
[fold]: welford-a5-fold.html
[timing]: welford-a5-timing.html
[divisors]: welford-a5-divisors.html
[preload]: welford-a5-preload.html
[aligned]: welford-a5-aligned.html
[basic]: https://github.com/limbochao/torch-learn/blob/2795a0c5/scripts/tests/welford/test_welford_norm_matrix.py#L46
[int]: https://github.com/limbochao/torch-learn/blob/2795a0c5/scripts/tests/welford/test_welford_norm_matrix.py#L386
