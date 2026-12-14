---
title: PR 51564 · Welford 掩码优化的逐文件解读与 A5 验证
---

# PR 51564 · Welford 掩码优化的逐文件解读与 A5 验证

同一个 `torch.var_mean`，为什么有时可以省掉三次状态更新中的 `tl.where`，有时却必须三次都保留？
[PR 51564][pr] 在 NPU Inductor 生成循环 Welford 代码时，先判断每条归约轴能否按选中的块长整除。
**每块都完整且只有归约轴边界条件**时，可以直接更新均值、中心平方和与计数。
**有尾块**时，三项状态要一起接受或拒绝同一个样本，多轴归约可以只构造一次有效性条件。

独立提交在 A5 上通过了 **15 项测试**。在已有同类优化的性能分支上，8192 列 LayerNorm 的标量处理时间
减少了 **9.6540 µs**，整个 kernel 的配对节省量为 **−0.1440 µs**，95% 区间跨过零。
这组数据支持消减整块的边界控制开销，11 个实测用例的单次 forward 均未显示可确认的加速。

## PR 改了哪些文件

PR 从 Ascend/pytorch 的 [`530ca48d9d`][base] 出发，在 `perf/inductor-reduction-mask-where` 分支
用[一个提交 `7880f4412e`][commit] 修改 3 个文件，新增 194 行，删除 40 行。[完整差异][diff]

| 文件 | 变更 | 为什么改在这里 |
| --- | ---: | --- |
| [`torch_npu/_inductor/codegen/triton.py`][mask] | +115 / −40 | 这一层同时知道归约轴、分块参数和掩码来源，可以决定哪些比较可省、哪些条件可共享。 |
| [`test/_inductor/test_reduction_mask_codegen.py`][rules] | +44 | 直接构造轴和 kernel，覆盖调优器在设备上未必会选到的边界组合。 |
| [`test/_inductor/test_var_mean.py`][var-test] | +35 | 在 A5 上同时检查方差、均值和生成代码，防止数值正确但条件又被重复展开。 |

### 为什么从代码生成层入手

循环 Welford 把归约轴（R 轴）分成多块，每轮处理一块。块中每个位置称为 lane，
跨轮维护 `mean`、`m2` 和 `weight`，分别是均值、相对均值的平方差之和与有效样本数。
掩码是标记每个位置是否有效的布尔条件。每轮先算出候选状态 `*_next`，再按掩码决定是否接受。
完成所有轮次后，才把各个 lane 的状态合并。
[循环更新][update]、[合并公式][merge]

基线有两处重复工作。在两个多轴测试中，即使分块正好覆盖整轴，生成器也会写出 `r1 < r1_numel` 的比较。
另外，`reduction()` 把多个轴的掩码拼成一段表达式，`welford_reduce()` 遍历三个累加器，
每次调用 `where_cond` 都把整段表达式写入生成代码。[基线轴掩码][old-mask]、[基线条件构造][old-cond]、[基线状态更新][old-update]

到 `triton_helpers.welford_reduce` 求候选状态时，输入已经是加载出来的值。合法的零和越界补的零数值相同，
单靠输入值无法区分。生成器则同时持有块长、索引和额外的载入条件，可以在这里证明等价性，
沿用原有的统计公式、状态合并方法和调优候选。

## `triton.py` 如何生成两条路径

### 1. 把整除判断留给每个分块候选

原有 `_has_constant_axis_mask` 处理 persistent 归约，也就是在一个块内完成归约的路径。
循环归约可以沿同一根轴走多轮，轴长与单轮处理的长度可以不同。PR 在 `NPUIndexTritonKernel`
新增 `_welford_full_tiles_condition()`，给循环 Welford 单独生成判断。[已有规则][persistent]、[新增函数][condition]

```python
    def _welford_full_tiles_condition(self) -> str | None:
        if not self.optimize_mask or self.persistent_reduction:
            return None
        reduction = self.find_reduction_node()
        if not is_welford_reduction(getattr(reduction, "reduction_type", "")):
            return None

        checks = []
        for symbol in self.reduction_axis_list():
            axis = self.range_tree_nodes[symbol]
            length = V.graph.sizevars.simplify(axis.length)
            if (
                not axis.is_tiling_axis
                or axis.is_split_axis
                or not isinstance(length, (int, sympy.Integer))
                or length <= 0
            ):
                return None
            checks.append(f"{length} % {axis.name.upper()}BLOCK_SUB == 0")
        # Every R axis must divide exactly by the actual constexpr autotune tile.
        return " and ".join(checks) or None
```

**Inductor 生成源码时**，先确认已启用 `optimize_mask`，且走循环 Welford 路径。
每条 R 轴都要参与分块、长度为静态正整数，且没有跨 program（独立的 kernel 执行实例）切分。
任一条件不满足就返回 `None`。
条件满足时，生成器得到一段非空的表达式字符串，`if full_tiles:` 检查的是这段字符串能否写入源码。

**Triton 编译每组调优候选时**，候选指定的实际块长 `BLOCK_SUB` 已是编译期常量，才算出整除式的真假。
例如对 257 列输入，生成器可以写出整除式。选中 `R1BLOCK_SUB = 64` 时，`257 % 64 = 1`，
编译器会保留尾块路径。整除判断本身不需要在设备循环中反复执行。
如果生成源码时就在 [`filter_masks()`][filter] 中无条件删掉 R 掩码，同一份源码下的非整除候选就会失去尾块保护。

对于长度 `L`、块宽 `B` 的轴，若 `L = q × B`，最后一个块的最大索引为
`(q − 1) × B + (B − 1) = L − 1`。各轴都满足这个式子，整块内每一个坐标才都合法。
如果一条 R 轴还拆给多个 program，局部上界还要考虑分片起点和长度，
全轴整除不足以推出每片都整除。[循环次数][loops]、[分片上界][upper]

用规则测试里的 `32 × 3136` 代入两组示例分块，可以看出为什么必须逐轴取余。

| `R2BLOCK_SUB × R1BLOCK_SUB` | 逐轴判断 | 实际覆盖 |
| --- | --- | --- |
| `16 × 64` | `32 % 16 = 0`，`3136 % 64 = 0` | `2 × 49` 个整块，全部坐标有效。 |
| `16 × 128` | `32 % 16 = 0`，`3136 % 128 = 64` | `2 × 25` 个块，每组最后一块只有 64 列有效。 |

第二组若只看元素总数，`(32 × 3136) ÷ (16 × 128) = 49`，恰好是整数。
嵌套循环实际访问 50 个块。按总数判断会误删两个尾块的保护。

### 2. 把轴长写成常量，并保留掩码的形状

`codegen_static_numels()` 把满足前置条件的循环轴长度写入 kernel，例如 `r1_numel = 257`。
循环轴的 `R1BLOCK_SUB` 由调优候选提供。若同时把它赋成 257，候选选出的 64 就会被覆盖，
循环次数和整除结果也会改变。因此只有原先无需循环的轴才会同时写入轴长和块长。[静态长度生成][numels]

`IterationRangesEntryNPUIndex._codegen_mask()` 遍历轴名和 `var_directions` 中的方向别名。
同一坐标参与不同方向的广播时会有 `r1`、`r1_1` 等名字，所有别名都要执行相同的判断。
PR 也把已有的静态向量外轴规则应用到它的别名。[掩码生成][mask]

下面是 A5 上生成的 257 列用例片段。整除分支用 `tl.full(r1.shape, True, tl.int1)`
保留一整条轴的布尔张量，尾块分支继续逐位置比较。保留形状很重要，例如将 `[X, 1]` 的行条件
与 `[1, R]` 的全真掩码相与，结果形状为 `[X, R]`。换成标量 `True` 只会得到 `[X, 1]`，
后续直接 `reshape` 无法把元素数从 X 变成 X × R。

```python
                r1_mask = tl.full(r1.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r1 < r1_numel
                tmp0 = tl.load(in_ptr0 + (r1 + 257*x0 + 2056*r2), r1_mask & r2_mask, other=0.0)
```

### 3. 将同一个条件交给三条状态更新

`reduction()` 先收集轴掩码和额外的 `_load_mask`。对于有掩码的多轴循环 Welford，
PR 用 `IndentedBuffer` 暂存将要写入 kernel 的代码，`mask_step` 返回生成的变量名。
其他路径继续返回表达式。用 `result_var` 作为前缀，能区分同一 kernel 中的不同归约。
[收集掩码][collect]、[创建临时变量][setup]

```python
        def mask_step(name, expr):
            if mask_setup is None:
                return expr
            var = f"{result_var}_{name}"
            mask_setup.writeline(f"{var} = {expr}")
            return var
```

生成器把每个轴的掩码恢复成对应的广播方向，逐元素相与，再按数据的排列顺序变形。
遇到额外的载入条件，最后再把它合入掩码。`str(var).startswith("r")` 和 `map(str, masks)`
让生成器在判断名字和拼接源码时也能处理编译器临时变量。归约后的结果继续携带外轴掩码。
[掩码变形][layout]、[结果掩码][result-masks]

为何先暂存？是否可以跳过这段计算，要看所有剩余条件。生成器在调用 `welford_reduce()` 前才插入
`mask_setup`。可做整块特化时，代码放在 `if not (整除条件)` 内。需要掩码时，在当前循环中构造一次，
下一轮随索引重新计算。[插入位置][emit]

```python
                if mask_setup:
                    if full_tiles:
                        self.compute.writeline(f"if not ({full_tiles}):")
                    with self.compute.indent(int(bool(full_tiles))):
                        self.compute.splice(mask_setup)
```

以下是 `where_cond` 的实际差异。`tval` 是候选新状态，`fval` 是进入本轮时的旧状态。[状态选择][where]

```diff
-            return TritonKernelOverrides.where(cond, tval, fval)
+            masked = TritonKernelOverrides.where(cond, tval, fval)
+            if full_tiles:
+                return f"{tval} if ({full_tiles}) else {masked}"
+            return masked
```

以 `torch.var_mean(x, dim=(0, 2), correction=0)`、`x.shape = (16, 8, 257)` 为例。
独立 PR 的 A5 代码对照选中 `16 × 64`。每个输出有 1024 个 lane，前四轮都接受样本，
第五轮只有列索引 256 有效。16 个 lane 的计数为 5，1008 个 lane 的计数为 4，
合计 `16 × 5 + 1008 × 4 = 4112`，正好等于 `16 × 257`。若把补零也纳入统计，计数会变成 5120。

下面的 `tmp2_valid` 先由 `[16, 1]` 和 `[1, 64]` 两个方向的掩码组合，再展平成 1024 个布尔值。
三个状态据此一起更新或一起保留。`weight == 0` 另行处理每个 lane 的第一个有效样本。

```python
                    tmp2_valid = tmp2_valid_r2 & tmp2_valid_r1
                    tmp2_valid = tl.broadcast_to((tmp2_valid), [R2BLOCK_SUB, R1BLOCK_SUB])
                    tmp2_valid = tl.reshape(tmp2_valid, [R2BLOCK_SUB* R1BLOCK_SUB])
                tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(tmp1, tmp2_mean, tmp2_m2, tmp2_weight, False)
                tmp2_mean_next = tl.where(tmp2_weight == 0, tmp1, tmp2_mean_next)
                tmp2_m2_next = tl.where(tmp2_weight == 0, 0.0, tmp2_m2_next)
                tmp2_mean = tmp2_mean_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
                tmp2_m2 = tmp2_m2_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_m2_next, tmp2_m2)
                tmp2_weight = tmp2_weight_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_weight_next, tmp2_weight)
```

因此，尾块路径把**三份内联条件合为一份**，仍需要三次状态选择。对 `(32, 64, 512)`，
当次选中 `32 × 512`，两个轴都整除，且只有 R 轴掩码，三项状态都能直接使用 `*_next`。
[基线和 PR 的生成代码对照][examples]

### 4. 区分轴边界、整行有效性和额外载入条件

即使能把 R 轴的比较折叠为真，`reduction()` 还要检查剩余条件，才能让 `where_cond` 直接采用新值。
PR 给内部的 `welford_reduce()` 传入 `full_tiles` 和 `outer_mask`，把整行条件放到循环结束、
统计量合并并恢复形状之后处理。[条件判断][guard]、[结果处理][finalize]

| 剩余条件 | PR 的处理 | 理由 |
| --- | --- | --- |
| 仅有 R 轴边界 | 全部 R 轴整除时直接更新三个状态 | 每个位置都贡献有效样本。 |
| 还含纯外轴掩码 | 仅限连续多轴 `welford_reduce` 且无需重排，整块时合并后只将无效行的三项结果置零 | 同一行内所有样本的有效性一致。 |
| 有额外 `_load_mask` | 状态更新继续使用完整条件 | 有效的轴坐标也可能落在填充区，或不满足间接索引约束。 |
| 外轴掩码需要跟随数据重排，或归约轴分散 | 保留循环内选择，必要时对条件做相同的 `permute` | 当前规则只能在已证明的行布局上后移条件。 |

这里的连续性检查关注归约轴在访问顺序中是否相邻。即使输入张量本身连续，归约维度也可能隔着输出维。
合并已有统计量的 `welford_combine` 不走外轴条件后移。后移只处理统计结果，输入读取和输出写回
各自仍须满足地址边界。[布局判断][contiguous]、[访存掩码][indexing]

下面这段代码位于循环外。它逐个处理已合并的三个统计量，把整行选择从每轮每个位置移到每个输出行。
有尾块时，循环内已经按完整条件选过状态，合并结果直接沿用。

```python
        for result, reduced_value in zip(results, reduced):
            expanded = self.reduction_resize(reduced_value, dim)
            if outer_mask:
                # On full tiles every R lane participates. Mask whole output rows once.
                expanded = f"tl.where(({outer_mask}), {expanded}, 0.0) if ({full_tiles}) else {expanded}"
            self.post_loop_combine.writeline(f"{result} = {expanded}")
```

为什么额外载入条件不能这样后移？同一行里的位置可能有不同的有效性。
例如一行宽度和块长都是 4，`_load_mask` 只允许前两个位置参与，读到的值为 `[2, 4, 0, 0]`。
尽管 `4 % 4 == 0`，正确计数仍为 2，均值为 3。省掉载入条件对应的状态选择，计数就会变成 4，
均值变成 1.5。这也解释了为什么 `_codegen_mask()` 能简化 R 轴比较，`where_cond` 还要单独检查剩余条件。

## 两个测试文件分别防什么回归

### `test_reduction_mask_codegen.py` 检查生成规则

[第一个新增测试][rules] 构造 `r2=32`、`r1=3136` 的循环归约，断言返回的条件包含两条轴的整除式。
它同时检查 `r1_mask` 和 `r1_1_mask`，并检查生成器写入 `r1_numel = 3136` 后仍给调优器保留
`R1BLOCK_SUB`。随后将外层 R 轴改成切分轴或动态长度，两次都要求返回 `None`。

[第二个新增测试][reject] 分别关闭掩码优化、取消轴分块、设轴长为零、把归约改为 `sum`，
检查四种情况都退出特化。这样即使设备总是选中同一组分块，也能检查不满足条件时的行为。

### `test_var_mean.py` 检查数值和生成代码

[新增的参数化测试][var-test] 在 Ascend 950 上执行 `(16, 8, 257)` 和 `(32, 64, 512)` 两种 FP32 输入。
测试开启 Welford，关闭 persistent 归约与 FX 图缓存，使用 `torch.compile(dynamic=False, fullgraph=True)`。
`run_and_get_code` 同时返回计算结果和源码。方差与均值都要通过 eager 对照，
容差为 `atol=1e-5`、`rtol=1e-3`。

只比较输出无法发现重复生成条件的问题。测试确认使用 `GridNpu`，再从源码中提取实际临时变量名，
检查最终的 `tl.reshape` 只生成一次，并逐一检查三个状态都使用该变量。这样允许临时变量重新编号，
也允许整块分支先取 `*_next`。这一步检查 Triton 源码，最终编译保留了哪些操作还要看后端产物。

```python
            match = re.search(r"(?m)^ +((tmp\d+)_valid) = tl\.reshape\(", code)
            self.assertIsNotNone(match, code)
            valid, result = match.groups()
            self.assertEqual(code.count(f"{valid} = tl.reshape("), 1)
            for field in ("mean", "m2", "weight"):
                target = f"{result}_{field}"
                update = f"tl.where({valid}, {target}_next, {target})"
                self.assertRegex(code, rf"(?m)^ +{target} = (?:{target}_next if [^\n]+ else )?{re.escape(update)}$")
```

2026-12-12 在 A5 上复测 `7880f4412e`，**6 项掩码规则、2 项多轴设备测试、7 项已有循环 Welford 回归全部通过**。
其中新增 2 项规则测试和 2 个参数化设备用例。已有回归覆盖大均值输入的状态合并及旧版原始矩合并。
[已有回归][regression]

使用 PR 对应版本的 `torch_npu`，从 Ascend/pytorch 源码根目录运行下面的测试。

```bash
export PYTHONPATH="$PWD/test:$PWD/test/_inductor${PYTHONPATH:+:$PYTHONPATH}"
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_SPLIT_REDUCTIONS=1
python -m pytest -q test/_inductor/test_welford_persistent_accuracy.py \
  test/_inductor/test_reduction_mask_codegen.py test/_inductor/test_var_mean.py \
  -k 'TestLoopedWelfordAccuracy or TestReductionMaskCodegen or looped_multi_axis_welford_reuses_state_mask'
```

上面的生成代码和分块来自独立采集，采集时关闭了跨 program 的归约切分。
采集版本 `66509503e5` 与最终提交的 `_inductor` 实现和测试逐文件相同。
测试断言关注同一个条件是否被复用，具体块长由每次调优决定。[采集版本及配置][examples]

**还可以补两类回归。** 新增测试没有直接断言外轴条件后移的边界。可以构造归约轴相邻、最后一组有无效行
的用例，检查整块路径只在合并后按行选择。再给同一形状加上逐元素的 `_load_mask`，
检查循环内三项状态都保留选择，并核对有效样本计数。

## A5 上哪些改动能体现在设备时间里

### 性能对照的范围

2026-12-14 的性能实验使用 [`perf/welford_upper_4096` 的 `4f2f9c8862`][perf-rev]。
该分支已通过[整块掩码消减][p3]和[多轴条件复用][p4]引入对应功能，`7880f4412e` 本身不在其提交历史里。
例如，分支还支持将部分单轴行向量化归约的行掩码后移，独立 PR 将这条规则限制在多轴。
因此下表衡量**分支上掩码优化的增量**，独立提交相对 master 的设备加速仍待直接测量。[分支判断][branch-guard]

- `on` 使用分支原实现。`off_mask` 关闭 R 轴掩码常量化、状态直接取新值和多轴条件复用。
  两组都开启 Welford，沿用相同的静态轴长、外轴处理、统计方法和启动参数。
- 在 NPU_A5 的 `pta_213_case` 环境使用 Ascend950PR_9579、PyTorch `2.13.0+cpu`、
  torch_npu `2.13.0.dev20261129`、Triton Ascend `3.6.0` 和 CANN `9.3.0-beta.1`。
  从 [NPU 性能脚本][perf-script] 取 9 个用例的输入和 forward，另补两例多轴 `var_mean`。
- 用 `output_code_0.py` 里的 kernel 源码匹配实测缓存，根据 `.ttir` 中的源码路径找到同目录的
  `.ttadapter`。只比较最终选中分块的文件。[产物匹配与计时方法][study]
  当前脚本的 [`WELFORD_COLLECT_TTADAPTER=1`][collector] 用于收集选中产物，`off_mask` 需要单独构造实验对照。
- 固定 `on` 选中的分块，预热后在同一进程对相同输入随机交错执行，3 轮各 24 组。
  每次 forward 汇总关联 kernel 的 `Duration(us)`。编译和主机耗时在计时范围之外。
  **配对节省量 Δ** 先在每组计算 `off_mask − on`，再取 72 个差值的中位数。正数表示省时。
  对配对差有放回重采样 4000 次得到 95% 区间。[设备明细][device]

| 用例 | 选中 kernel 的 `.ttadapter` 变化 | 关闭 µs | 开启 µs | Δ µs | Δ 的 95% 区间 µs |
| --- | --- | ---: | ---: | ---: | ---: |
| LayerNorm 8192 列 | 少 3 处边界分支 | 373.7580 | 373.9060 | −0.1440 | [−0.5540, +0.3130] |
| `batchnorm` | 少 2 处分支 | 5.3245 | 5.3730 | −0.0545 | [−0.1125, +0.0400] |
| `instancenorm` | 少 2 处分支 | 21.1480 | 21.1715 | −0.0180 | [−0.1385, +0.0830] |
| `var_512` | 少 1 处分支和 1 次逻辑或 | 5.8195 | 5.7940 | +0.0225 | [−0.0320, +0.0860] |
| LayerNorm 8976 列 | 各少 1 次行数上、下界计算 | 6.6690 | 6.6490 | +0.1325 | [−0.0370, +0.1925] |
| LayerNorm 4544 列 | 相同，后端已消去比较 | 7.4740 | 7.4230 | −0.0540 | [−0.2240, +0.0990] |
| `groupnorm_large` | 归约和逐元素两个 kernel 均相同 | 7.5480 | 7.5840 | −0.0495 | [−0.1630, +0.0595] |
| LayerNorm 5036 列 | 相同，尾块有 940 列 | 14.4230 | 14.4055 | +0.0190 | [−0.0355, +0.0940] |
| `tail_block`，8191 列 | 相同，尾块有 1023 列 | 498.8705 | 498.2210 | +0.0665 | [−1.0950, +1.4650] |
| `full_reduction` | 相同，R 轴按 program 切分 | 3.0745 | 3.0590 | −0.0030 | [−0.0220, +0.0040] |
| `var_257` | 相同，后端已复用条件 | 4.8000 | 4.8045 | −0.0030 | [−0.0155, +0.0070] |

关闭、开启两列各取设备时间中位数，直接相减可能与配对 Δ 不同。表中 11 个区间都包含零。
GroupNorm 的耗时包括归约与逐元素两个 kernel。按文件逐字节核对，12 对中有 7 对相同。
`.ttadapter` 是 Ascend 后端的中间表示，表中分支数按文件中的静态位置统计。
[各用例的完整名称、分块、文件哈希和操作计数][adapter]

精度方面，`tail_block` 的输入为 `10000 + randn`。两组输出最大绝对差为 0，
但 `on` 与 eager 最大绝对差约 `0.0007555`，约 2.08% 元素超出本轮 FP32 阈值
`atol=1e-4, rtol=1e-3`。该例只列性能，另外 10 例通过精度对照。[对照方法与精度记录][study]

### 8192 列 LayerNorm 为什么标量时间下降，整核耗时接近

输入是 `4 × 2048 × 8192` 的 FP32 张量，每块处理两行、每行 4096 列。
关闭优化时，输出循环的 `.ttadapter` 先从列起点 `%41` 算出有效列数 `%47`，再判断是否需要补零。

```mlir
          %44 = arith.addi %41, %c4096 : index
          %45 = arith.maxsi %41, %c8192 : index
          %46 = arith.minsi %44, %45 : index
          %47 = arith.subi %46, %41 : index
          %48 = arith.cmpi slt, %47, %c4096 : index
          scf.if %48 {
            linalg.fill ins(%cst_3 : f32) outs(%alloc_20 : memref<2x4096xf32>)
          } {hivm.unlikely_condition}
```

两轮的 `%41` 分别为 0 和 4096，算出的 `%47` 都是 4096，所以 `%48` 两轮都为假。
输入、权重、偏置三处读取都使用这个条件。开启优化后，输入拷贝从动态列数 `2×?` 变为固定的 `2×4096`。

```mlir
          memref.copy %reinterpret_cast_19, %alloc_20 : memref<2x4096xf32, strided<[8192, 1], offset: ?>> to memref<2x4096xf32>
```

整个文件少了 1 个整数比较、3 个 `scf.if` 和 3 个分支内的 `linalg.fill`。
三处读各省去两个 `memref.subview`，写回再省去一个子视图和一个 `tensor.extract_slice`。
两轮原本就不会执行补零，去掉的是判断和动态切片，读写的有效数据量相同。标量时间下降与这些变化一致。
[选中产物][adapter] 中关闭和开启版本的 SHA-256 前缀分别为 `783a50dd`、`9c3ccabd`。

| 同一个 kernel 的 profiler 指标 | 关闭 µs | 开启 µs | 配对 Δ µs | 95% 区间 µs |
| --- | ---: | ---: | ---: | ---: |
| 向量核标量处理 `aiv_scalar_time` | 30.0785 | 20.3585 | +9.6540 | [+9.5680, +9.7945] |
| 向量计算 `aiv_vec_time` | 88.5680 | 88.4625 | +0.0490 | [−0.0270, +0.1855] |
| 数据搬入 `aiv_mte2_time` | 341.1530 | 341.5170 | −0.5325 | [−0.9830, +0.3130] |
| 整核 `Duration` | 373.7580 | 373.9060 | −0.1440 | [−0.5540, +0.3130] |

标量处理、向量计算和数据搬入可以重叠。搬入仍约 341 µs，接近整核的 374 µs。
这与部分标量工作被搬运覆盖的解释一致。单独看标量时间会高估 forward 能节省的时间。
另一组实验同时切换了统一计数和分块中心矩合并，测到的 **19.4045 µs** 属于完整整块路径的合计收益。
[分支的统计方法][moments]、[完整路径对照][study]

### 257 列的条件复用为什么没有继续减少操作

性能分支对 `var_257` 选中 `16 × 128`，列方向分为 `128 + 128 + 1`。
在两版更早的 Triton 中间表示 `.ttir` 中，第 58 行都只生成一个 `arith.andi` 结果 `%tmp0_48`，
第 70–72 行的三个 `arith.select` 都引用它。生成源码中内联三次的条件已被编译器合并，
两份 `.ttadapter` 的 SHA-256 都以 `4603e3ec` 开头，逐字节相同。

相同的多轴归约换成 `var_512` 后，性能分支选中 `16 × 256`，两个轴都能整除。
输入拷贝从 `1×?×?` 变成 `1×16×256`，省去两次长度比较、一次逻辑或及一个补零分支。
标量时间的配对节省量为 `0.2220 µs`，整核为 `0.0225 µs`，后者的区间仍跨零。
[中间表示对照][adapter]、[设备时间][device]

## 还有哪些可验证的优化空间

- **只给最后一块保留列保护。** 当前整除判断覆盖整个候选。5036 列按 1024 分块时，
  只要最后 940 列存在，前四块也走通用输出循环。可以先让前四块使用固定宽度，只对最后一块检查边界。
  验证时检查整块内的动态切片是否消失、尾块样本数和数值是否正确，再比较设备时间。
- **对 8192 列检查输入的第二遍读取。** 统计阶段读过两块输入，输出阶段又读了一遍。
  第二遍逻辑读取量为 `4 × 2048 × 8192 × 4 B = 256 MiB`。尝试片上复用时需一并检查缓冲区容量和并行度。
  该实验没有采集 L2 命中率，实际外部内存流量仍需单独测量。[读取位置与分块对照][study]

[pr]: https://gitcode.com/Ascend/pytorch/pull/51564
[base]: https://gitcode.com/Ascend/pytorch/blob/530ca48d9d917d2eabf28181be251d7554335e8d/torch_npu/_inductor/codegen/triton.py#L4135
[commit]: https://gitcode.com/luqichao/pytorch_new/commit/7880f4412e3d6d14acadecc43c4982df0aea5191
[diff]: https://gitcode.com/Ascend/pytorch/pull/51564/diffs
[mask]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L498
[rules]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/test/_inductor/test_reduction_mask_codegen.py#L105
[var-test]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/test/_inductor/test_var_mean.py#L303
[update]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4296
[merge]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/runtime/triton_helpers.py#L131
[old-mask]: https://gitcode.com/Ascend/pytorch/blob/530ca48d9d917d2eabf28181be251d7554335e8d/torch_npu/_inductor/codegen/triton.py#L510
[old-cond]: https://gitcode.com/Ascend/pytorch/blob/530ca48d9d917d2eabf28181be251d7554335e8d/torch_npu/_inductor/codegen/triton.py#L4542
[old-update]: https://gitcode.com/Ascend/pytorch/blob/530ca48d9d917d2eabf28181be251d7554335e8d/torch_npu/_inductor/codegen/triton.py#L4293
[persistent]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4137
[condition]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4158
[filter]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4180
[loops]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L711
[upper]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L486
[numels]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L2619
[collect]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4364
[setup]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4568
[layout]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4601
[result-masks]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4553
[emit]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4964
[where]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4665
[examples]: welford-mask-where-pr51564.html
[guard]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4639
[finalize]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4345
[contiguous]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4050
[indexing]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L5392
[reject]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/test/_inductor/test_reduction_mask_codegen.py#L136
[regression]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/test/_inductor/test_welford_persistent_accuracy.py#L131
[perf-rev]: https://gitcode.com/luqichao/pytorch_new/commit/4f2f9c886293ac6212a3f943ec649f205832c053
[p3]: https://gitcode.com/luqichao/pytorch_new/commit/b778031ee4487cb3925a43de0aefa0504f81cac1
[p4]: https://gitcode.com/luqichao/pytorch_new/commit/52e3d53d67571775d7c514e41b821376a80d8a8d
[branch-guard]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4353
[perf-script]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L347
[collector]: https://github.com/limbochao/torch-learn/blob/36647b08f18d9342f696cb63266aeab1f700758b/scripts/tests/welford/README.md#L109
[device]: assets/welford-ttadapter-pr51564-pr51565/device.csv
[adapter]: assets/welford-ttadapter-pr51564-pr51565/ttadapter.csv
[study]: welford-ttadapter-pr51564-pr51565.html
[moments]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4499
