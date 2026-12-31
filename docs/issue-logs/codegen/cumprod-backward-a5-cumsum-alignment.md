---
title: A5 上 cumprod 反向计算中的 UB 未对齐与静默精度错误
---

# A5 上 cumprod 反向计算中的 UB 未对齐与静默精度错误

**待修复。建议由 AscendNPU-IR 的 HIVM 对齐与 RegBase 累加模板维护者联合排查。**
在 Ascend950 上，`cumprod_backward` 的两个自动调优候选都因片上缓冲区（UB）地址未对齐而失败。
将其中的零计数提取成一个独立 Triton kernel 后，分块 `[1,8,4]` 复现设备错误，
改成 `[2,8,4]` 会执行成功却返回错误结果。两种分块的扫描轴相同，末维都只有 4 个 int32。

**已经定界到 BiShengIR 对展平后布局的处理和累加模板对行距的要求不一致。**
编译器在 `vcumsum` 输入端保留了 16 字节行距，输出端使用 32 字节行距。
对同一份编译输入只关闭展平，输入输出行距都变为 32 字节，两条原始测试及独立复现均通过。
目前没有对产品代码或原用例作修复。建议保留用例和所有精度检查。

## 快速复现

[复现脚本和离线编译步骤][repro] 在 `scripts/repro/cumprod_backward_a5/`。
选定一张可用 A5 卡并将其映射为逻辑卡 0 后，在脚本目录分别运行以下命令。
每条命令使用独立进程，以免第一次设备异常影响后续检查。

```bash
python -u repro.py
python -u repro.py --rows 2
bash run_cases.sh
```

前两条分别触发设备异常和精度错误。第三条运行包含这两个场景在内的六项回归，
问题版本退出码为 1。只要有一项没有通过，就保留非零退出码。

| 条件 | 实测结果 |
| --- | --- |
| 默认 `[1,8,4]` | 在 `torch.npu.synchronize()` 报 `507035`，设备详情为 `errcode 340` |
| `[2,8,4]` | 同步完成，CPU 逐元素对比失败 |
| `[1,8,4]` 仅保留比较和读写 | 通过 |
| `[1,8,8]` 保留扫描 | 通过 |
| `[1,8,4]` 关闭展平 | 通过 |
| `[2,8,4]` 关闭展平 | 通过 |

实测于 2026-12-31，设备 `Ascend950PR_9579`，28 个计算核心、56 个向量核心，Python 3.11.15。
PyTorch `2.13.0+cpu`（`cf30153c`），torch_npu `2.13.0.dev20261230`（`7d6ac3a7`），
CANN `9.3.0-beta.1`。主验证使用 Triton-Ascend `3.6.0+dev20261230182053`，
包内 manifest 指向 AscendNPU-IR `a036411f`。各构建隔离加载，使用独立缓存。

## 两条原始测试为何触发同一问题

`TritonAutomation`（`eb108254`）的 `testcase/inductorfeaturecases/inductor_community_cases_213/` 中，
`test_torchinductor.py::GPUTests` 的两条测试都对 `x.cumprod(dim=1).sum()` 求梯度，
对比 eager 和 `torch.compile(fullgraph=True)` 的前向值及梯度。

| 用例 | 失败时的输入 | 零元素 | PreRun 候选 |
| --- | --- | ---: | --- |
| `test_cumprod_backward_npu` | `[4,8,64]` | 0 | `c19` |
| `test_cumprod_backward_with_zeros_npu` | `[4,8,32]` | 128 | `c16` |

`ReduceOps.cpp` 的 `cumprod_backward` 对普通张量可以用 `is_zero.any().item()`
判断是否走无零快路径。编译跟踪使用 FakeTensor，不能据输入值作此判断，两条图都包含
`is_zero.cumsum(dim)`。这里的前缀和记录每个位置以前及当前位置出现过多少个零。

失败发生在融合核 `triton_per_fused_arange_bitwise_and_bitwise_not_0` 的候选预运行阶段（PreRun）。
两条测试实测的候选编号不同，配置相同。以下为参数摘要。

```text
Y0BLOCK_SUB=1  R0_2BLOCK_SUB=8  X1BLOCK_SUB=4  runtime_blocks=(2,4)
compile_mode=simd_simt_template  multibuffer=False  num_warps=1  num_stages=2
RuntimeError: ... error code is 507035
The extend info: errcode:(340) errorStr: The address for VEC to access UB is not aligned.
```

## 从 Triton 到 BiShengIR 的定界

独立复现只使用 Triton、张量分配及设备同步。它不依赖 Inductor、自动调优或其他融合算子。
输入为连续 FP32 张量 `[4,8,64]`，步长 `[512,64,1]`，初值 1，只有 `a[:,4,:]` 为零。
以下摘自复现脚本，`add` 是整数加法，`1` 表示沿长度为 8 的中间维扫描。

```python
zeros = (vals == 0.0).to(tl.int32)
if SCAN:
    zeros, = tl.associative_scan((zeros,), 1, add)
tl.store(out + idx, zeros, mask)
```

两条原始融合核中，Triton 交给 BiShengIR 的 TTAdapter 中间表示都有下面的调用。
输入类型、扫描轴和方向均与计算语义一致。

```mlir
%49 = func.call @triton_cumsum(%48, %c1_i32, %false) : (tensor<1x8x4xi32>, i32, i1) -> tensor<1x8x4xi32>
```

### 二维路径为什么报未对齐

默认编译会去掉长度为 1 的维度，扫描轴随之从 1 变为 0，仍沿 8 个元素累计。
比较和类型转换产生连续的 `memref<32xi32>`，再经 `memref.expand_shape` 恢复为 `[8,4]`。
在 `hivm-enable-stride-align` 之前，`vcumsum` 的输入和输出均带有 32 字节行对齐标记。
该步骤结束后，输入仍为连续布局 `memref<8x4xi32>`，只有输出变为 `strided<[8,1]>`。

对同一份 TTAdapter 输入执行两次 `bishengir-compile`，第二次仅增加 `--enable-flatten=false`。
下表从 LLVM IR 的模板实参提取步长，单位是 int32 元素。二维路径也在 c19 和 c16 上独立核对过。

| 分块 | 模板 | 默认输入 → 输出 | 关闭展平后输入 → 输出 |
| --- | --- | --- | --- |
| `[1,8,4]` | `cumsum_2d_int32_t_dim0` | `[4,1] → [8,1]` | `[8,1] → [8,1]` |
| `[2,8,4]` | `cumsum_3d_int32_t_dim1` | `[32,4,1] → [64,8,1]` | `[64,8,1] → [64,8,1]` |

`Cumsum.cpp` 中，二维 dim0 会构造 `[8,1,4]` 视图并走整型 `oneway_cumsum_plain_seq`。
第 284 至 296 行按 32 字节向上取整处理宽度，从 `src->strides[0]` 取得唯一的 `stride0`。
以下摘自第 270 至 272 行，加载与存储共用该步长。

```cpp
vlds(x2, src_ptr + r_offset * stride0, j * num_per_reg, NORM);
vadd(acc, acc, x2, mask);
vsts(acc, dst_ptr + r_offset * stride0, j * num_per_reg, NORM_B32, mask);
```

例如第 2 行从输入基址偏移 `4 × 4 = 16` 字节读取，已不满足这条路径的 32 字节对齐要求。
存储也偏移 16 字节，而输出布局要求偏移 32 字节。仅把写地址改为使用输出步长，仍会留下读地址问题。

### 三维路径为什么会静默算错

独立用例 `--rows 2` 保留三维形状。实测首个切片如下，重复运行时错误元素总数会变化。

```text
零标记       [0, 0, 0, 0, 1, 0, 0, 0]
CPU 参考     [0, 0, 0, 0, 1, 1, 1, 1]
NPU 实测     [0, 0, 1, 1, 1, 1, 2, 2]
```

此处走 `Cumsum.cpp` 第 310 至 324 行，先调用 `transpose_dim_01` 将前两维交换，再在临时区累加。
下面是根据模板源码和实测步长推导的解释，尚未逐条追踪设备指令。

- `Cumulative.h` 第 148 至 187 行按 32 字节块搬运。末维 4 个 int32，`burst_len` 向上取整为 1 块。
- `DMAUtils.h` 第 1784 至 1791 行按块计算搬运间隔。输入重复步长为 4 个元素，
  `src_gap = ceil(4 / 8) - 1 = 0`。因此相邻搬运起点相隔 1 块，即 8 个 int32。
- 连续源布局每行只有 4 个 int32，实际取到的行会从 0、1、2、3 变成 0、2、4、6。
  第 4 行的零会提前到索引 2 参与累加，与实测吻合。

此精度风险由独立分块验证。原始两条 pytest 在候选预运行时已经报错，未观察到它们静默返回错误梯度。

## 版本分界和未确认项

固定 PyTorch、torch_npu、CANN 和失败候选，抽测了 16 个 Triton-Ascend 构建。
以下是关键批次，日期均为 2026 年。固定回放使用同一份融合核和实测输入，完整测试重新执行自动调优。

| Triton-Ascend 构建号 | 包内 AscendNPU-IR | 固定回放 c19 和 c16 | 两条完整测试 |
| --- | --- | --- | --- |
| `20261122220350` | 未列出 | 均在 PlanMemory 编译失败 | 均通过 |
| `20261123182112` | `ff18b9ee` | 均在 PlanMemory 编译失败 | 均通过 |
| `20261124182112` | `1c4e2c06` | 均报 507035 | 均报 507035 |
| `20261229` | 未列出 | 均报 507035 | 均报 507035 |
| `20261230182053` | `a036411f` | 均报 507035 | 均报 507035 |
| 同一 12 月 30 日构建，仅目标融合核关闭展平 | `a036411f` | 每个核四个输出均通过 CPU 对比 | 均通过 |

**已测包中，完整用例的通过与失败分界在 11 月 23 日至 24 日之间。**
23 日缓存中能看到相应 TTAdapter 文件，但没有设备二进制。24 日缓存中同样分块已生成二进制。
`NPUCachingAutotuner` 在有可用候选时会过滤编译失败项，当前配置下会向上抛出预运行异常。
这解释了为什么编译阶段放行了更多候选，完整测试反而开始失败。

固定最新的最小 TTAdapter 输入和 CANN，只替换上述 23 日、24 日及 12 月 30 日的 BiShengIR。
三份 `EnableStrideAlign` 入口 IR 逐字节相同。23 日单独运行该 pass 时报告
`memref.alloc` 的布局符号数量不符，完整编译报 `PlanMemory Traverse IR Failed`。
24 日和 12 月 30 日均能编译，并产生相同的对齐后 IR。
进一步折叠浮点输入侧等价的 `expand_shape → cast → collapse_shape` 视图链后，
23 日的 pass 也能输出与后两版相同的行距不一致布局。

[077cc0c0][cast] 修改了 cast 布局传播和动态分配符号，值得用于排查编译失败何时解除。
尚未单独回退此提交，也未找到相同固定候选曾在默认配置下正确运行的历史构建。
**不能据此认定 11 月 24 日是对齐缺陷首次引入的日期。**

## 修复建议和验收

1. 在 `EnableStrideAlign.cpp` 及 `PropagateAlignUtil.cpp` 检查对齐标记经 `expand_shape`
   回传到一维分配时，是否丢失分行约束。若展平后无法保留约束，可在进入 `vcumsum`
   前物化对齐布局，或为此种形状保留行维。
2. 核对二维向量读写、三维转置搬运各自的前置条件。若允许使用紧凑输入，需实现支持该行距的访存路径。
   禁止展平只用于定界，跳过报错候选也覆盖不到三维静默错误。
3. 用新缓存执行 `bash run_cases.sh`。要求六项均通过，两条默认扫描逐元素匹配 CPU，
   且不依赖 `enable_flatten=False`。离线核对实际模板参数满足对应的读写、搬运约束。
4. 在原用例目录执行下列节点。两条测试都要通过原有的前向与梯度检查，另需核对固定分块能正确执行，
   防止只因调优跳过问题候选而通过。

```bash
python -m pytest -q test_torchinductor.py::GPUTests::test_cumprod_backward_npu
python -m pytest -q test_torchinductor.py::GPUTests::test_cumprod_backward_with_zeros_npu
```

## 源码定位

- PyTorch `cf30153c` 的 `aten/src/ATen/native/ReduceOps.cpp`，`cumprod_backward`。
- torch_npu `7d6ac3a7` 的 `torch_npu/_inductor/runtime/triton_heuristics.py`，
  第 944 至 993 行处理编译结果，第 1608 至 1637 行处理预运行。
- [AscendNPU-IR 实测版本][ir] 的 `bishengir/lib/Dialect/HIVM/Transforms/AlignBuffer/`
  负责对齐传播。模板位于 `bishengir/lib/Template/` 下的 `lib/RegBase/Vector/Cumsum.cpp`、
  `include/RegBase/Cumulative/Cumulative.h` 和 `include/RegBase/DMAUtils.h`。

[repro]: https://github.com/limbochao/torch-learn/tree/main/scripts/repro/cumprod_backward_a5
[ir]: https://gitcode.com/Ascend/AscendNPU-IR/commit/a036411f11b91bccaac3fd05166d0c798ee02ca0
[cast]: https://gitcode.com/Ascend/AscendNPU-IR/commit/077cc0c082fdf751bf44f65ee0e331b7c924f6b1
