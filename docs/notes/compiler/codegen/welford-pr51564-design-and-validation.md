---
title: PR 51564 · 计算均值和方差时，Welford 可以省掉哪些判断？
---

# PR 51564 · 计算均值和方差时，Welford 可以省掉哪些判断？

假设每次读 4096 个数。一行有 8192 个数，读两次刚好读完，还需要逐个检查有没有越界吗？
如果这一行少一个数，第二次读取就会多出一个空位。算均值时，怎样才能跳过它？

[PR 51564][pr] 改了 PyTorch 编译器为昇腾 NPU 生成的代码。原来的 Welford 循环能正确计算均值和方差，
但在每轮更新时会反复判断同一个样本能不能计入统计。新代码**能证明每一块都装满时，省去相应的边界判断。
多维归约仍需判断时，只生成一份条件，供均值、平方差之和和计数共用。** 统计公式、合并方式和分块选择保持不变。

独立 PR 在 Ascend 950（A5）上通过了 **15 项回归**。
另一条性能分支上，11 个用例中有 5 个简化了后端生成的代码，**没有一例测出明确的单次前向加速**。
[查看验证范围和计时](#results)

<a id="design"></a>

## 为什么读到两个零，却只能算一个

以 PR 里的 [`torch.var_mean` 测试][var-test]为例。它对输入的第 0 维和第 2 维求方差与均值，保留中间一维。

```python
# x 的形状为 (16, 8, 257)
variance, mean = torch.var_mean(x, dim=(0, 2), correction=0)
```

结果有 8 组。任选一组，把对应的 `x[:, i, :]` 看成一张 **16 行、257 列**的表，共 `16 × 257 = 4112` 个样本。
把许多输入汇成一个结果的过程叫归约，这里的行和列就是两个归约轴（R 轴）。
这次实测中，计算程序每轮处理 16 行、每行 64 列。前四轮覆盖 256 列，第五轮每行只剩 1 列。
最后这块没装满，称为尾块。

Welford 算法可以边读数据边更新统计量。块内的每个位置跨轮保留三个数
`(mean, m2, weight)`，依次是均值、相对均值的平方差之和、已计入的样本数。
所有块处理完，再把各位置的统计量[合并][merge]。本例用 `correction=0`，最终方差等于合并后的 `m2` 除以 4112。

列号从 0 开始。跟踪同一行中每块的前两格，第一格依次对应列 `0、64、128、192、256`，第二格对应列 `1、65、129、193、257`。
假设前四轮这两格每次都读到 5，两个位置的状态都是 `(5, 0, 4)`。
第五轮，一个读到了输入里真实的 0，另一个越过了行尾，读取指令用 0 填了空位。

<figure>
  <a href="assets/welford-pr51564/tail-mask.svg">
    <img src="assets/welford-pr51564/tail-mask.svg"
         alt="第五轮索引 256 的真实零把状态更新为 (4, 20, 5)，索引 257 的补零让状态保持 (5, 0, 4)。">
  </a>
  <figcaption>图 1　每个小格代表一列。第五轮每行只有第一格贡献样本，另外 63 格都保留旧状态。</figcaption>
</figure>

- **列索引 256** 有真实样本。五个数 `[5, 5, 5, 5, 0]` 的均值是 4，平方差之和为 `4 × (5 − 4)² + (0 − 4)² = 20`，新状态是 `(4, 20, 5)`。
- **列索引 257** 只有填充值。这个位置仍然只有四个样本，保留 `(5, 0, 4)`。

代码用一组逐位置的布尔值标记哪些样本有效，这组标记叫**掩码**。
[读取时][old-mask]，`tl.load` 用它避免越界访问。[更新时][old-update]，`tl.where(有效, 新值, 旧值)` 用它排除补零。
光看读到的数值，已经分不清这两个零。

把各位置的计数相加，前四轮全部有效，第五轮只有 16 个位置有效，合计 `4 × 16 × 64 + 16 = 4112` 个样本。
若把每轮的所有位置都算进去，就会得到 `5 × 16 × 64 = 5120`，多算了 **1008 个补零**。

<a id="implementation"></a>

## 原来重复做了什么，PR 怎么改

调用 `torch.compile` 后，PyTorch 的编译器 Inductor 为 NPU 生成 Triton 代码，再由后端编译成在设备上运行的程序（kernel）。
改动集中在 [`torch_npu/_inductor/codegen/triton.py`][diff]。这一层知道输入的边界和哪些位置还有额外限制，能把轴长和候选块长写进同一条判断。
[更新统计量的函数][update]拿到的已经是加载后的值，无法单靠数值识别补零。

旧代码先[把两个轴的掩码组合起来][old-cond]，再把同一段表达式分别写进均值、平方差之和和计数的更新。
即使每块都装满，源码里也有这三次选择。下面用伪代码表示一次循环内的变化，`next` 表示把本轮数据算进去得到的候选状态。

```diff
- mean   = 选择(组合行列条件(), next.mean,   mean)
- m2     = 选择(组合行列条件(), next.m2,     m2)
- weight = 选择(组合行列条件(), next.weight, weight)
+ valid  = 组合行列条件()
+ mean   = 选择(valid, next.mean,   mean)
+ m2     = 选择(valid, next.m2,     m2)
+ weight = 选择(valid, next.weight, weight)
```

**有尾块时，三份条件变成一份。** 257 列按 64 列分块，三项状态必须接收同一批样本，所以能共用 `valid`。
下一轮的坐标变了，要重新算。前四轮和第五轮执行同一段循环代码，五轮都保留三次选择。

**全是整块时，三次选择也可以省掉。** 另一组输入的形状是 `(32, 64, 512)`，每个输出要统计 32 行、512 列，实际分块正好是 `32 × 512`。
行列坐标总是合法，又没有其他限制，每个位置都应该更新。编译后相当于直接执行
`mean, m2, weight = next.mean, next.m2, next.weight`。

<figure>
  <a href="assets/welford-pr51564/state-updates.svg">
    <img src="assets/welford-pr51564/state-updates.svg"
         alt="基线内联三份条件。全是整块时直接取三个新值。有尾块时每轮一份 valid 供三个 tl.where 共用。">
  </a>
  <figcaption>图 2　只统计决定是否接收样本的选择。首次采样的初始化逻辑保持不变。</figcaption>
</figure>

### 编译器怎么知道每一块都装满

当归约轴的长度已知、参与分块且没有分给多个程序实例时，Inductor 写出轴长，把块长留给自动调优器尝试。Triton 编译每个候选方案时，块长已经确定，
这时就能检查**每个轴的长度能否被该轴的块长整除**。取余在编译时完成，设备每轮无需再算。

| 归约范围 | 每轮处理 | 编译时的判断 | 循环里怎么更新 |
| --- | --- | --- | --- |
| `16 × 257` | `16 × 64` | `257 % 64 = 1`，最后一块不满 | 每轮组合一次条件，选择三次 |
| `32 × 512` | `32 × 512` | 两个轴的余数都是 0 | 直接采用三个新值 |
| `8192` 列 | `4096` 列 | `8192 % 4096 = 0`，两块都满 | 可去掉列边界比较 |

上表只考虑归约轴边界。**整除只能保证坐标在范围内。** 假设一行恰好有 4 个位置，另有条件规定只有前两个有效。
读到 `[2, 4, 0, 0]` 时，正确均值是 3。删掉这个条件就会算成 1.5。
所以即使整除，编译器仍要[检查其他掩码](#dsl-guards)。

<a id="results"></a>

## 结果对吗？运行快了吗？

**独立 PR 的 15 项回归全部通过。** 2026 年 12 月 12 日在 A5 上运行了 6 项掩码规则测试、
2 项多轴 `var_mean` 测试和 7 项已有 Welford 回归。多轴测试把编译后的方差和均值与 PyTorch 直接执行（eager）的结果对照，
还检查了生成的源码，确保三项更新使用同一个条件。[测试与复现命令](#regression)

**性能实验测的是另一条分支上这两项优化的增量。** 12 月 14 日，实验在[性能分支][perf-rev]上固定分块和启动参数，
只切换掩码简化与条件复用。11 个用例的单次前向设备耗时差，95% 置信区间都包含 0。
这批数据没有显示稳定加速，独立 PR 相对原始基线的耗时差仍未直接测量。

下面两例分别展示了编译和执行如何影响收益。表中箭头从关闭优化指向开启优化，耗时只包含设备运行时间。

| 用例 | 编译后发生了什么 | 单次前向的设备耗时中位数 |
| --- | --- | --- |
| 257 列 `var_mean` | 后端本来就会合并三份重复表达式，开关两版的后端中间代码逐字节相同 | 4.8000 → 4.8045 µs |
| 8192 列 LayerNorm（层归一化） | 每次都读满 4096 列，后端改用固定宽度拷贝，少了 3 处分支 | 373.7580 → 373.9060 µs |

第二例每次用同一份输入分别运行两个版本，用关闭时的耗时减去开启时的耗时，再取 72 组差值的中位数。
按这种方法计算，标量控制部分节省了 **9.6540 µs**，但数据搬入仍需约 **341 µs**。
设备可以一边搬数据一边做标量计算，省下来的工作可能与搬运重叠。整个 kernel 的配对节省量为
**−0.1440 µs**，95% 置信区间为 **[−0.5540, +0.3130] µs**，无法确认整体变快或变慢。

另一次实验还改了计数和统计量合并方式，8192 列用例节省了 [19.4045 µs](#full-path)。
这个数字属于多项改动的合计效果。性能实验中还有一例 [8191 列的精度例外](#accuracy)，该例保留计时结果，未计为精度通过。

---

需要复核实现时，可从[代码改动](#code)和[完整生成代码](#dsl-diff)开始。
核对实验可看[独立 PR 回归](#regression)、[11 例耗时](#a5-results)、[后端代码](#adapter-diff)和[实验设置](#a5-comparison)。

<a id="code"></a>

## 附录一　从 PR 找到生成的代码

[独立提交 `7880f4412e`][commit] 基于 [`530ca48d9d`][base]，只改了三个文件。
[`triton.py`][mask] 负责生成代码，[`test_reduction_mask_codegen.py`][rules] 验证生成规则，
[`test_var_mean.py`][var-test] 验证设备输出和生成代码。两项改动分别来自 [PR 51190][parent] 的
[整除判定][proof-origin]和[条件复用][where-origin]。原 PR 中的分块中心矩和循环展开没有随之引入。

<a id="dsl-numels"></a>

### 第一步　让编译器针对每个候选块长做判断

[`_welford_full_tiles_condition()`][condition] 只处理开启掩码优化的循环 Welford。
归约轴都要参与分块，长度是已知的正整数，且没有跨多个程序实例切分。
如果一根轴分给多个实例，即使全长整除，也无法保证各自的[分片上界][upper]刚好对齐。
任何一项不满足，函数都返回 `None`，沿用原有保护。一次处理完整归约的 [persistent 路径][persistent] 有自己的规则。

能生成条件时，[`codegen_static_numels()`][numels] 把已知轴长写进函数体，例如 `r1_numel = 257`。
`R1BLOCK_SUB` 仍是调优器提供的编译期常量（`tl.constexpr`）。此时生成器手里是一段表达式，
还不知道它是真是假，不能在 [`filter_masks()`][filter] 里提前删掉掩码。

<details markdown="1">
<summary>展开看整块判定的实现和逐轴取余的反例</summary>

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

对于长度 `L`、块宽 `B` 的轴，若 `L = q × B`，最后一个块的最大索引为
`(q − 1) × B + (B − 1) = L − 1`。各轴都满足这个式子，整块内每一个坐标才都合法。

用规则测试里的 `32 × 3136` 代入两组示例分块，可以看出为什么必须逐轴取余。

| `R2BLOCK_SUB × R1BLOCK_SUB` | 逐轴判断 | 实际覆盖 |
| --- | --- | --- |
| `16 × 64` | `32 % 16 = 0`，`3136 % 64 = 0` | `2 × 49` 个整块，全部坐标有效。 |
| `16 × 128` | `32 % 16 = 0`，`3136 % 128 = 64` | `2 × 25` 个块，每组最后一块只有 64 列有效。 |

第二组若只看元素总数，`(32 × 3136) ÷ (16 × 128) = 49`，恰好是整数。
嵌套循环实际访问 50 个块。按总数判断会误删两个尾块的保护。

<p>外层循环每次固定 16 行，内层循环从第 0 列重新开始。两组各有一个只装了 64 列的尾块，
  它们分属不同的外层迭代。一次内层迭代不能用下一组的有效列填满当前组的空位。</p>
  <a href="assets/welford-pr51564/axis-tiles.svg">
    <img src="assets/welford-pr51564/axis-tiles.svg"
         alt="两组各 16 行。块宽 64 时每组有 49 个整块，块宽 128 时每组有 24 个整块和 1 个尾块。">
  </a>

</details>

<a id="dsl-load"></a>

### 第二步　用同一个判断保护读取和更新

[`_codegen_mask()`][mask] 给每个归约轴和它的方向别名（如 `r1_1`）写入同一条整除条件。
整除时用 `tl.full(axis.shape, True, tl.int1)` 保留原形状，后面才能按行列广播。
否则仍然比较坐标和上界。`tl.load` 的地址和填充值都不变。

<a id="dsl-valid"></a>

对仍有掩码的多轴循环，[`reduction()`][collect] 收集条件，[`mask_step`][setup] 给中间结果命名。
在 257 列用例中，两份掩码的形状是 `[16, 1]` 和 `[1, 64]`。
[相与、广播、展平][layout]后，`tmp2_valid` 就有 1024 个布尔值，与这轮的 1024 个位置一一对应。
生成器在[本轮更新前][emit]插入这段计算。

<a id="dsl-update"></a>

[`where_cond`][where] 决定是否接受新状态。以修改后的均值为例，生成的这一行保留了两种可能。

```python
                tmp2_mean = tmp2_mean_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
```

代入 `16 × 64` 后走 `else`，`m2` 和 `weight` 也用同一个 `tmp2_valid`。
另外两条 `tl.where(tmp2_weight == 0, ...)` 处理第一次采样，决定如何初始化候选值。
它们和“这次样本是否有效”是两个问题，PR 只简化后者。

<a id="dsl-full"></a>

<details markdown="1">
<summary>展开对照 512 列的整块路径</summary>

```python
                tmp2_mean = tmp2_mean_next if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
```

当次分块为 `32 × 512`，两个余数都是 0。编译器选择 `tmp2_mean_next`，生成 `tmp2_valid` 的代码随之消失。

```diff
--- master/var-512.py
+++ mask/var-512.py
@@ -81,3 +81,5 @@
 def triton_red_fused_var_mean_0(in_ptr0, out_ptr0, out_ptr2, x0_numel, r2_numel, r1_numel, X0BLOCK, R2BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
+    r2_numel = 32
+    r1_numel = 512
     x0_offset = tl.program_id(0) * X0BLOCK
     base_r2= tl.arange(0, R2BLOCK_SUB)
@@ -91,15 +93,25 @@
         for loop_r2 in range(loops_r2):
             r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[:,None]
-            r2_mask = r2 < r2_numel
+            r2_mask = tl.full(r2.shape, True, tl.int1) if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else r2 < r2_numel
             for loop_r1 in range(loops_r1):
                 r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
-                r1_mask = r1 < r1_numel
+                r1_mask = tl.full(r1.shape, True, tl.int1) if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else r1 < r1_numel
                 tmp0 = tl.load(in_ptr0 + (r1 + 512*x0 + 32768*r2), r1_mask & r2_mask, other=0.0)
                 tmp1 = tl.reshape(tmp0, [R2BLOCK_SUB* R1BLOCK_SUB])
+                if not (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0):
+                    tmp2_valid_r2 = tl.ravel(triton_helpers.promote_to_tensor(r2_mask))
+                    tmp2_valid_r2 = (tmp2_valid_r2 & tl.full([R2BLOCK_SUB], True, tl.int1))
+                    tmp2_valid_r2 = tmp2_valid_r2.reshape([R2BLOCK_SUB, 1])
+                    tmp2_valid_r1 = tl.ravel(triton_helpers.promote_to_tensor(r1_mask))
+                    tmp2_valid_r1 = (tmp2_valid_r1 & tl.full([R1BLOCK_SUB], True, tl.int1))
+                    tmp2_valid_r1 = tmp2_valid_r1.reshape([1, R1BLOCK_SUB])
+                    tmp2_valid = tmp2_valid_r2 & tmp2_valid_r1
+                    tmp2_valid = tl.broadcast_to((tmp2_valid), [R2BLOCK_SUB, R1BLOCK_SUB])
+                    tmp2_valid = tl.reshape(tmp2_valid, [R2BLOCK_SUB* R1BLOCK_SUB])
                 tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(tmp1, tmp2_mean, tmp2_m2, tmp2_weight, False)
                 tmp2_mean_next = tl.where(tmp2_weight == 0, tmp1, tmp2_mean_next)
                 tmp2_m2_next = tl.where(tmp2_weight == 0, 0.0, tmp2_m2_next)
-                tmp2_mean = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_mean_next, tmp2_mean)
-                tmp2_m2 = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_m2_next, tmp2_m2)
-                tmp2_weight = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_weight_next, tmp2_weight)
+                tmp2_mean = tmp2_mean_next if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
+                tmp2_m2 = tmp2_m2_next if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_m2_next, tmp2_m2)
+                tmp2_weight = tmp2_weight_next if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_weight_next, tmp2_weight)
         tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 0)
```

</details>

<a id="dsl-guards"></a>

### 第三步　检查是否还有别的条件

[`reduction()`][guard] 在去掉三次选择前会区分逐元素限制和整行限制。
如果一行中的样本要么全有效、要么全无效，就有机会把行条件移到[统计量合并之后][finalize]。

| 剩余条件 | PR 的处理 | 理由 |
| --- | --- | --- |
| 仅有 R 轴边界 | 全部 R 轴整除时直接更新三个状态 | 每个位置都贡献有效样本。 |
| 还含纯外轴掩码 | 仅限连续多轴 `welford_reduce` 且无需重排，整块时合并后只将无效行的三项结果置零 | 同一行内所有样本的有效性一致。 |
| 有额外 `_load_mask` | 状态更新继续使用完整条件 | 有效的轴坐标也可能落在填充区，或不满足间接索引约束。 |
| 外轴掩码需要跟随数据重排，或归约轴分散 | 保留循环内选择，必要时对条件做相同的 `permute` | 当前规则只能在已证明的行布局上后移条件。 |

这里的连续性检查关注归约轴在访问顺序中是否相邻。即使输入张量本身连续，归约维度也可能隔着输出维。
合并已有统计量的 `welford_combine` 不走外轴条件后移。后移只处理统计结果，输入读取和输出写回
各自仍须满足地址边界。[布局判断][contiguous]、[访存掩码][indexing]

257 列的例子中，外层循环用 `min(x0_offset + X0BLOCK, x0_numel)` 限定了输出范围，没有单独的 `x0_mask`。
下面用另一组代码展示行掩码保留的位置。

<details markdown="1">
<summary>补充 DSL · 有 x0_mask 时，行条件在哪里生效？</summary>

这里用[性能分支][perf-rev]的 `var_512` 对照掩码位置。该分支的 `on` 版本选中 `16 × 256`，
与独立 PR 的 `32 × 512` 分开看。第 107 行的读取仍有 `x0_mask`。

```python
                tmp0 = tl.load(in_ptr0 + (r1 + 512*x0 + 32768*r2), r1_mask & r2_mask & x0_mask, other=0.0)
```

第 147–150 行在合并后处理行条件，写回时仍把它传给 `tl.store`。

```python
        tmp1 = tl.where((x0_mask), tmp2.reshape([X0BLOCK_SUB, 1, 1]), 0.0) if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tmp2.reshape([X0BLOCK_SUB, 1, 1])
        tmp5 = tl.where((x0_mask), tmp3.reshape([X0BLOCK_SUB, 1, 1]), 0.0) if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tmp3.reshape([X0BLOCK_SUB, 1, 1])
        tmp6 = tl.where((x0_mask), tmp4.reshape([X0BLOCK_SUB, 1, 1]), 0.0) if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tmp4.reshape([X0BLOCK_SUB, 1, 1])
        tl.store(out_ptr0 + (x0 + tl.arange(0, 1)), tmp1, x0_mask)
```

这几行展示行保护出现的位置。本次 `X0BLOCK_SUB=1`，64 行可以整除，`x0_mask` 最终为真。
`off_mask` 也保留了外层行条件处理。这个例子没有单独测量行掩码后移的耗时。

</details>

<a id="dsl-diff"></a>
<a id="dsl-tail"></a>

### 257 列用例的完整 Triton 源码对照

两版都只生成一个 `triton_red_fused_var_mean_0`。表中行号对应 A5 采集的 `var-257.py`。
沿着 `tmp0` 读入、`tmp2_valid` 判断、`tmp2_mean` 更新这三处，就能看到变化。
[采集版本和分块](#regression)

| 读取顺序 | 修改前 | 修改后 | 对照要点 |
| --- | ---: | ---: | --- |
| 编译入口与签名 | 57–81 | 57–81 | `R2BLOCK_SUB`、`R1BLOCK_SUB` 都是 `tl.constexpr` |
| [轴长与循环](#dsl-numels) | 82–90 | 82–92 | 增加两个轴长常量，保留块长参数 |
| [外层行边界](#dsl-guards) | 87 | 89 | `x0` 只遍历有效行，本例没有独立的 `x0_mask` |
| [边界比较与读取](#dsl-load) | 91–98 | 93–100 | 两个轴掩码增加整除分支，`tl.load` 不变 |
| [组合有效性条件](#dsl-valid) | 内联在 102–104 | 101–110 | 将重复表达式移到本轮第一次使用之前 |
| [候选状态与选择](#dsl-update) | 99–104 | 111–116 | 保留首次采样处理，三项更新共用条件 |
| [统计量合并与写回](#dsl-store) | 105–113 | 117–125 | 分别写出均值和方差 |

<details markdown="1">
<summary>展开完整差异，含编译入口与调用参数</summary>

```diff
--- master/var-257.py
+++ mask/var-257.py
@@ -57,57 +57,69 @@
 triton_red_fused_var_mean_0 = async_compile.triton('triton_red_fused_var_mean_0', '''
 import triton
 import triton.language as tl

 from torch._inductor.runtime import triton_helpers, triton_heuristics
 from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
 from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

 import torch
 import torch_npu
 if not torch_npu.npu.is_initialized() and torch_npu.npu._is_in_bad_fork():
     torch_npu.npu._initialized = True
 from torch_npu._inductor.runtime import triton_heuristics as triton_heuristics
 from torch_npu._inductor.runtime import triton_helpers
 from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math

 @triton_heuristics.reduction(
     size_hints={'x0': 8, 'r2': 16, 'r1': 257},
     reduction_hint=ReductionHint.DEFAULT,
     filename=__file__,
     triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'x0_numel': 'i32', 'r2_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
     inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_var_mean_0', 'mutated_arg_names': [], 'backend_hash': 'E15689D5CC4390DF149F37F563F376CE09D138FAC206888B9D6337552A3CC2CF', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r2', 'r1'], 'axis_static_values': (('x0', 8), ('r2', 16), ('r1', 257)), 'low_dims': {2}, 'num_load': 1, 'num_store': -1, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
 )
 @triton.jit
 def triton_red_fused_var_mean_0(in_ptr0, out_ptr0, out_ptr2, x0_numel, r2_numel, r1_numel, X0BLOCK, R2BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
+    r2_numel = 16
+    r1_numel = 257
     x0_offset = tl.program_id(0) * X0BLOCK
     base_r2= tl.arange(0, R2BLOCK_SUB)
     loops_r2 = (r2_numel + R2BLOCK_SUB - 1) // R2BLOCK_SUB
     base_r1= tl.arange(0, R1BLOCK_SUB)
     loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
     for x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
         tmp2_mean = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
         tmp2_m2 = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
         tmp2_weight = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
         for loop_r2 in range(loops_r2):
             r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[:,None]
-            r2_mask = r2 < r2_numel
+            r2_mask = tl.full(r2.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r2 < r2_numel
             for loop_r1 in range(loops_r1):
                 r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
-                r1_mask = r1 < r1_numel
+                r1_mask = tl.full(r1.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r1 < r1_numel
                 tmp0 = tl.load(in_ptr0 + (r1 + 257*x0 + 2056*r2), r1_mask & r2_mask, other=0.0)
                 tmp1 = tl.reshape(tmp0, [R2BLOCK_SUB* R1BLOCK_SUB])
+                if not (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0):
+                    tmp2_valid_r2 = tl.ravel(triton_helpers.promote_to_tensor(r2_mask))
+                    tmp2_valid_r2 = (tmp2_valid_r2 & tl.full([R2BLOCK_SUB], True, tl.int1))
+                    tmp2_valid_r2 = tmp2_valid_r2.reshape([R2BLOCK_SUB, 1])
+                    tmp2_valid_r1 = tl.ravel(triton_helpers.promote_to_tensor(r1_mask))
+                    tmp2_valid_r1 = (tmp2_valid_r1 & tl.full([R1BLOCK_SUB], True, tl.int1))
+                    tmp2_valid_r1 = tmp2_valid_r1.reshape([1, R1BLOCK_SUB])
+                    tmp2_valid = tmp2_valid_r2 & tmp2_valid_r1
+                    tmp2_valid = tl.broadcast_to((tmp2_valid), [R2BLOCK_SUB, R1BLOCK_SUB])
+                    tmp2_valid = tl.reshape(tmp2_valid, [R2BLOCK_SUB* R1BLOCK_SUB])
                 tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(tmp1, tmp2_mean, tmp2_m2, tmp2_weight, False)
                 tmp2_mean_next = tl.where(tmp2_weight == 0, tmp1, tmp2_mean_next)
                 tmp2_m2_next = tl.where(tmp2_weight == 0, 0.0, tmp2_m2_next)
-                tmp2_mean = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_mean_next, tmp2_mean)
-                tmp2_m2 = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_m2_next, tmp2_m2)
-                tmp2_weight = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_weight_next, tmp2_weight)
+                tmp2_mean = tmp2_mean_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
+                tmp2_m2 = tmp2_m2_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_m2_next, tmp2_m2)
+                tmp2_weight = tmp2_weight_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_weight_next, tmp2_weight)
         tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 0)
         tmp2 = triton_helpers.promote_to_tensor(tmp3)
         tmp6 = triton_helpers.promote_to_tensor(tmp4)
         tmp7 = triton_helpers.promote_to_tensor(tmp5)
         tl.store(out_ptr0 + (x0 + tl.arange(0, 1)), tmp2, None)
         tmp8 = tl.full([1], 4112.0, tl.float32)
         tmp9 = (tmp6 / tmp8)
         tl.store(out_ptr2 + (x0 + tl.arange(0, 1)), tmp9, None)
 ''', device_str='npu')
```

</details>

<a id="dsl-source"></a>

<details markdown="1">
<summary>修改前 · c3e87d8f2a · 单独查看或复制完整 DSL（第 58–112 行）</summary>

```python
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
if not torch_npu.npu.is_initialized() and torch_npu.npu._is_in_bad_fork():
    torch_npu.npu._initialized = True
from torch_npu._inductor.runtime import triton_heuristics as triton_heuristics
from torch_npu._inductor.runtime import triton_helpers
from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.reduction(
    size_hints={'x0': 8, 'r2': 16, 'r1': 257},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'x0_numel': 'i32', 'r2_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_var_mean_0', 'mutated_arg_names': [], 'backend_hash': 'E15689D5CC4390DF149F37F563F376CE09D138FAC206888B9D6337552A3CC2CF', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r2', 'r1'], 'axis_static_values': (('x0', 8), ('r2', 16), ('r1', 257)), 'low_dims': {2}, 'num_load': 1, 'num_store': -1, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused_var_mean_0(in_ptr0, out_ptr0, out_ptr2, x0_numel, r2_numel, r1_numel, X0BLOCK, R2BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r2= tl.arange(0, R2BLOCK_SUB)
    loops_r2 = (r2_numel + R2BLOCK_SUB - 1) // R2BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        tmp2_mean = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
        tmp2_m2 = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
        tmp2_weight = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
        for loop_r2 in range(loops_r2):
            r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[:,None]
            r2_mask = r2 < r2_numel
            for loop_r1 in range(loops_r1):
                r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
                r1_mask = r1 < r1_numel
                tmp0 = tl.load(in_ptr0 + (r1 + 257*x0 + 2056*r2), r1_mask & r2_mask, other=0.0)
                tmp1 = tl.reshape(tmp0, [R2BLOCK_SUB* R1BLOCK_SUB])
                tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(tmp1, tmp2_mean, tmp2_m2, tmp2_weight, False)
                tmp2_mean_next = tl.where(tmp2_weight == 0, tmp1, tmp2_mean_next)
                tmp2_m2_next = tl.where(tmp2_weight == 0, 0.0, tmp2_m2_next)
                tmp2_mean = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_mean_next, tmp2_mean)
                tmp2_m2 = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_m2_next, tmp2_m2)
                tmp2_weight = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_weight_next, tmp2_weight)
        tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 0)
        tmp2 = triton_helpers.promote_to_tensor(tmp3)
        tmp6 = triton_helpers.promote_to_tensor(tmp4)
        tmp7 = triton_helpers.promote_to_tensor(tmp5)
        tl.store(out_ptr0 + (x0 + tl.arange(0, 1)), tmp2, None)
        tmp8 = tl.full([1], 4112.0, tl.float32)
        tmp9 = (tmp6 / tmp8)
        tl.store(out_ptr2 + (x0 + tl.arange(0, 1)), tmp9, None)
```

</details>

<details markdown="1">
<summary>修改后 · 66509503e5 · 单独查看或复制完整 DSL（第 58–124 行）</summary>

```python
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
if not torch_npu.npu.is_initialized() and torch_npu.npu._is_in_bad_fork():
    torch_npu.npu._initialized = True
from torch_npu._inductor.runtime import triton_heuristics as triton_heuristics
from torch_npu._inductor.runtime import triton_helpers
from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.reduction(
    size_hints={'x0': 8, 'r2': 16, 'r1': 257},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'x0_numel': 'i32', 'r2_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_var_mean_0', 'mutated_arg_names': [], 'backend_hash': 'E15689D5CC4390DF149F37F563F376CE09D138FAC206888B9D6337552A3CC2CF', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r2', 'r1'], 'axis_static_values': (('x0', 8), ('r2', 16), ('r1', 257)), 'low_dims': {2}, 'num_load': 1, 'num_store': -1, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused_var_mean_0(in_ptr0, out_ptr0, out_ptr2, x0_numel, r2_numel, r1_numel, X0BLOCK, R2BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
    r2_numel = 16
    r1_numel = 257
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r2= tl.arange(0, R2BLOCK_SUB)
    loops_r2 = (r2_numel + R2BLOCK_SUB - 1) // R2BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        tmp2_mean = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
        tmp2_m2 = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
        tmp2_weight = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
        for loop_r2 in range(loops_r2):
            r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[:,None]
            r2_mask = tl.full(r2.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r2 < r2_numel
            for loop_r1 in range(loops_r1):
                r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
                r1_mask = tl.full(r1.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r1 < r1_numel
                tmp0 = tl.load(in_ptr0 + (r1 + 257*x0 + 2056*r2), r1_mask & r2_mask, other=0.0)
                tmp1 = tl.reshape(tmp0, [R2BLOCK_SUB* R1BLOCK_SUB])
                if not (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0):
                    tmp2_valid_r2 = tl.ravel(triton_helpers.promote_to_tensor(r2_mask))
                    tmp2_valid_r2 = (tmp2_valid_r2 & tl.full([R2BLOCK_SUB], True, tl.int1))
                    tmp2_valid_r2 = tmp2_valid_r2.reshape([R2BLOCK_SUB, 1])
                    tmp2_valid_r1 = tl.ravel(triton_helpers.promote_to_tensor(r1_mask))
                    tmp2_valid_r1 = (tmp2_valid_r1 & tl.full([R1BLOCK_SUB], True, tl.int1))
                    tmp2_valid_r1 = tmp2_valid_r1.reshape([1, R1BLOCK_SUB])
                    tmp2_valid = tmp2_valid_r2 & tmp2_valid_r1
                    tmp2_valid = tl.broadcast_to((tmp2_valid), [R2BLOCK_SUB, R1BLOCK_SUB])
                    tmp2_valid = tl.reshape(tmp2_valid, [R2BLOCK_SUB* R1BLOCK_SUB])
                tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(tmp1, tmp2_mean, tmp2_m2, tmp2_weight, False)
                tmp2_mean_next = tl.where(tmp2_weight == 0, tmp1, tmp2_mean_next)
                tmp2_m2_next = tl.where(tmp2_weight == 0, 0.0, tmp2_m2_next)
                tmp2_mean = tmp2_mean_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
                tmp2_m2 = tmp2_m2_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_m2_next, tmp2_m2)
                tmp2_weight = tmp2_weight_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_weight_next, tmp2_weight)
        tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 0)
        tmp2 = triton_helpers.promote_to_tensor(tmp3)
        tmp6 = triton_helpers.promote_to_tensor(tmp4)
        tmp7 = triton_helpers.promote_to_tensor(tmp5)
        tl.store(out_ptr0 + (x0 + tl.arange(0, 1)), tmp2, None)
        tmp8 = tl.full([1], 4112.0, tl.float32)
        tmp9 = (tmp6 / tmp8)
        tl.store(out_ptr2 + (x0 + tl.arange(0, 1)), tmp9, None)
```

</details>

<a id="dsl-store"></a>

**怎样读最后两次写回？** 两版在循环结束后都调用 `triton_helpers.welford` 合并统计量。
`out_ptr0` 先写均值，`out_ptr2` 再写 `m2 / 4112`。外层调用把两块输出缓冲区换序返回，
所以调用者拿到的仍然是 `(方差, 均值)`。

```python
            triton_red_fused_var_mean_0.run(arg0_1, buf0, buf3, 8, 16, 257, stream=raw_stream0)
            del arg0_1
        return (buf3, buf0, )
```

<a id="regression"></a>

## 附录二　独立 PR 的 15 项回归

| 测试 | 通过数 | 检查内容 |
| --- | ---: | --- |
| [掩码生成规则][rules] | 6 | 检查两个轴的整除式、方向别名与块长参数，遇到动态轴、切分轴等情况要[保留保护][reject] |
| [多轴 `var_mean`][var-test] | 2 | 两组输入的方差和均值与 eager 一致，并且三个状态共用一次生成的条件 |
| [已有循环 Welford 回归][regression] | 7 | 覆盖大均值输入的状态合并及旧版原始矩合并 |

其中新增两项规则测试和两个参数化设备用例。新增测试没有直接覆盖外轴条件后移的全部边界，
例如最后一组含无效行或同一行中还有逐元素的 `_load_mask`。

<details markdown="1">
<summary>展开查看源码断言与 A5 复现命令</summary>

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

2026-12-12，Ascend 950，Python 3.11.15，PyTorch `2.13.0+cpu`，torch_npu `2.13.0.dev20261212`，
Triton Ascend `3.6.0+dev20261210182109`。使用默认 NPU 后端，分别加载基线和独立提交的 `_inductor`。

使用 PR 对应版本的 `torch_npu`，从 Ascend/pytorch 源码根目录运行下面的测试。

```bash
export PYTHONPATH="$PWD/test:$PWD/test/_inductor${PYTHONPATH:+:$PYTHONPATH}"
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_SPLIT_REDUCTIONS=1
python -m pytest -q test/_inductor/test_welford_persistent_accuracy.py \
  test/_inductor/test_reduction_mask_codegen.py test/_inductor/test_var_mean.py \
  -k 'TestLoopedWelfordAccuracy or TestReductionMaskCodegen or looped_multi_axis_welford_reuses_state_mask'
```

</details>

### 为什么文中同一个输入会有两种分块

据[当时的 A5 采集记录][capture]，上文展示的 Triton 源码（DSL）来自 `c3e87d8f2a` 和 `66509503e5`。
记录中注明，更新基线只新增 `.gitcode/opensource-repo-layout.yaml`，相关代码和测试与独立 PR 的对应版本一致。
采集时用 [BestTilingRecorder][recorder] 在关闭 split reduction 的对照脚本中记录实际选中的配置。
基线与 PR 每种输入各生成一个 kernel，PR 在两种配置下都仅生成一次最终 `tmp2_valid = tl.reshape(...)`。

| `var_mean` 输入 | 独立 PR 的源码对照 | 性能分支的计时对照 |
| --- | --- | --- |
| `(16, 8, 257)` | `16 × 64`，列方向 5 轮 | `16 × 128`，列方向 3 轮 |
| `(32, 64, 512)` | `32 × 512`，1 个整块 | `16 × 256`，4 个整块 |

两次实验分别调优。回归检查的是条件复用和数值，未要求调优器选定某个块长。
源码中仍能看到两种分支，实际留下哪一种由编译该候选时的整除结果决定。

<a id="a5-results"></a>

## 附录三　A5 上 11 个用例的设备耗时

2026-12-14 的性能实验使用 [`perf/welford_upper_4096` 的 `4f2f9c8862`][perf-rev]。
该分支已通过[整块掩码消减][p3]和[多轴条件复用][p4]引入对应功能，`7880f4412e` 本身不在其提交历史里。
例如，分支还支持将部分单轴行向量化归约的行掩码后移，独立 PR 将这条规则限制在多轴。
下表衡量**分支上掩码优化的增量**，独立提交相对 master 的设备加速仍待直接测量。[分支判断][branch-guard]

在 NPU_A5 的 `pta_213_case` 环境中，取 [NPU 性能脚本][perf-script] 的 9 个用例，另补 2 例多轴 `var_mean`。
`on` 为分支原实现。`off_mask` 关闭 [R 轴掩码常量化][branch-mask]、[状态直接取新值][branch-where]和[多轴条件复用][branch-share]。
两版都开启 Welford、行级算术外提与整块统计，分块和启动参数固定为 `on` 的选择。

每次 forward 对设备 kernel 的 `Duration(us)` 求和，排除编译和主机耗时。
**配对节省量 Δ** 取同一输入下 72 组 `off_mask − on` 的中位数，正数表示省时。
表中 LN 指 LayerNorm，`.ttadapter` 是 Ascend 后端的中间表示。仅比较选中分块的产物。

| 用例 | 选中 kernel 的 `.ttadapter` 变化 | 关闭 µs | 开启 µs | Δ µs | Δ 的 95% 区间 µs |
| --- | --- | ---: | ---: | ---: | ---: |
| LN 8192 | 少 3 处边界分支 | 373.7580 | 373.9060 | −0.1440 | [−0.5540, +0.3130] |
| `batchnorm` | 少 2 处分支 | 5.3245 | 5.3730 | −0.0545 | [−0.1125, +0.0400] |
| `instancenorm` | 少 2 处分支 | 21.1480 | 21.1715 | −0.0180 | [−0.1385, +0.0830] |
| `var_512` | 少 1 处分支和 1 次逻辑或 | 5.8195 | 5.7940 | +0.0225 | [−0.0320, +0.0860] |
| LN 8976 | 各少 1 次行数上、下界计算 | 6.6690 | 6.6490 | +0.1325 | [−0.0370, +0.1925] |
| LN 4544 | 相同，后端已消去比较 | 7.4740 | 7.4230 | −0.0540 | [−0.2240, +0.0990] |
| `groupnorm_large` | 归约和逐元素两个 kernel 均相同 | 7.5480 | 7.5840 | −0.0495 | [−0.1630, +0.0595] |
| LN 5036 | 相同，尾块有 940 列 | 14.4230 | 14.4055 | +0.0190 | [−0.0355, +0.0940] |
| LN 8191（`tail_block`） | 相同，尾块有 1023 列 | 498.8705 | 498.2210 | +0.0665 | [−1.0950, +1.4650] |
| `full_reduction` | 相同，R 轴按 program 切分 | 3.0745 | 3.0590 | −0.0030 | [−0.0220, +0.0040] |
| `var_257` | 相同，后端已复用条件 | 4.8000 | 4.8045 | −0.0030 | [−0.0155, +0.0070] |

关闭、开启两列各取设备时间中位数，直接相减可能与配对 Δ 不同。表中 11 个区间都包含零。
GroupNorm 的耗时包括归约与逐元素两个 kernel。按文件逐字节核对，12 对中有 7 对相同。
LN 8191 与 eager 对照时有元素超出容差，该例只引用编译和计时结果。
[设备明细][device] · [分块、哈希和操作计数][adapter] · [采样与精度说明](#a5-comparison)

<a id="adapter-diff"></a>

### 哪些变化保留到了后端

5 个用例的 `.ttadapter` 有变化，其中 4 个减少了边界分支，LN 8976 简化了有效行数的计算。
其余 6 个用例的文件逐字节相同。文件比较只覆盖这一阶段的中间代码，最终设备耗时仍需实测。

<details markdown="1">
<summary>展开查看 5 个用例的操作计数和 LN 8192 的代码对照</summary>

下表比较 `off_mask → on`。各列给出整个 `.ttadapter` 文件中**静态操作的净减少数**，每处只数一次。
`cmpi` 做整数比较，`scf.if` 是条件分支，`fill` 填充缓冲区，`subview` 取内存子区域，
`extract_slice` 截取张量的有效范围。

| 用例 | `cmpi` | `scf.if` | `fill` | `subview` | `extract_slice` | 变化位置 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| LN 8192 | 1 | 3 | 3 | 7 | 1 | 输出循环的输入、权重、偏置和写回 |
| `batchnorm` | 2 | 2 | 2 | 5 | 1 | 统计、输出各一次输入读取，另有输出写回 |
| `instancenorm` | 2 | 2 | 2 | 5 | 1 | 首块之后的统计循环和输出循环 |
| `var_512` | 2 | 1 | 1 | 2 | 0 | 两轴长度检查及合并条件的 1 条 `arith.ori` 一起消失 |
| LN 8976 | 0 | 0 | 0 | 0 | 0 | 少 1 条 `arith.minsi` 和 1 条 `arith.maxsi`，仍须保护尾行 |

LN 8976 说明整列有效时仍可能有无效行。199 行按每块 2 行处理，最后一块只有 1 行。
原先额外把有效行数限制在 0 到 2 之间的操作被消除，但第 27 行仍要比较行数是否小于 2，
第 31–32 行的读和第 88 行的写仍保留 `?×8976` 的动态行数。直接去掉这些掩码可能越界。

**LN 8192 从动态长度拷贝到固定宽度拷贝**

输入是 `4 × 2048 × 8192` 的 FP32 张量，每块处理两行、每行 4096 列。
[选中产物][adapter] 中关闭和开启版本的 SHA-256 前缀分别为 `783a50dd`、`9c3ccabd`。
开启时，DSL 中的 R 轴条件可以在编译时确定。

```python
                r2_mask = tl.full(r2.shape, True, tl.int1) if (8192 % R2BLOCK_SUB == 0) else r2 < r2_numel
                tmp7 = tl.load(in_ptr0 + (r2 + 8192*x1 + 16777216*y0), r2_mask & x1_mask, other=0.0)
```

关闭优化时，`.ttadapter` 第 96 行开始输出循环。第 103–113 行先算出有效列数 `%47`，
再决定是否补零，并按有效列数复制输入。类型中的 `?` 表示运行时才能确定的长度。

```mlir
          %44 = arith.addi %41, %c4096 : index
          %45 = arith.maxsi %41, %c8192 : index
          %46 = arith.minsi %44, %45 : index
          %47 = arith.subi %46, %41 : index
          %48 = arith.cmpi slt, %47, %c4096 : index
          scf.if %48 {
            linalg.fill ins(%cst_3 : f32) outs(%alloc_20 : memref<2x4096xf32>)
          } {hivm.unlikely_condition}
          %subview = memref.subview %reinterpret_cast_19[0, 0] [2, %47] [1, 1] : memref<2x4096xf32, strided<[8192, 1], offset: ?>> to memref<2x?xf32, strided<[8192, 1], offset: ?>>
          %subview_21 = memref.subview %alloc_20[0, 0] [2, %47] [1, 1] : memref<2x4096xf32> to memref<2x?xf32, strided<[4096, 1]>>
          memref.copy %subview, %subview_21 : memref<2x?xf32, strided<[8192, 1], offset: ?>> to memref<2x?xf32, strided<[4096, 1]>>
```

把两次迭代的列偏移 `%41` 代入上面的表达式，可以直接看出为什么分支永远不成立。

| `%41` | `%44 = 起点 + 4096` | `%45 = max(起点, 8192)` | `%46 = min(%44, %45)` | `%47 = %46 - 起点` | `%48` |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 4096 | 8192 | 4096 | 4096 | 假 |
| 4096 | 8192 | 8192 | 8192 | 4096 | 假 |

开启后，第 103 行直接复制 `2×4096` 的输入。行跨度仍为 8192，起始地址仍随行和列偏移变化。

```mlir
          memref.copy %reinterpret_cast_19, %alloc_20 : memref<2x4096xf32, strided<[8192, 1], offset: ?>> to memref<2x4096xf32>
```

- 输入、权重和偏置共用第 107 行的 `%48`。原第 108、117、126 行各有一处 `scf.if`。
  开启后，第 103、107、111 行直接复制，每次少构造源和目的两个子视图，合计少 6 处。
- 写回时，原第 142–144 行截取有效输出，再写入目的子视图。开启后第 122 行直接写整块，
  又少 1 处 `subview` 和 1 处 `extract_slice`。
- 两版都保留 5 处 `memref.copy`。整块上原来的 3 处条件填充都不会执行。
  **省下的是长度计算、条件控制和动态切片，不能按少执行 3 次填充或少读 3 块数据估算收益。**

</details>

<details markdown="1">
<summary>展开查看另外 6 个用例及 var_mean 的条件复用</summary>

| 用例 | 关闭和开启 51564 时观察到的现象 |
| --- | --- |
| LN 4544、`groupnorm_large` | R 可整除。`.ttir` 的 `arith.cmpi` 分别从 1、2 处变成 0，到了 `.ttadapter` 两版均已消除 |
| LN 5036、8191 | R 不能整除。最后一块分别有 940、1023 列有效，两版都必须处理尾块 |
| `full_reduction` | R0 是切分轴，即使 8192 可被 1024 整除也不通过整块判断，DSL 就相同 |
| `var_257` | 257 列按 128 分成 128、128、1。DSL 复用条件，编译器在两版中也都复用了同一条件 |

性能分支对 `var_257` 选中 `16 × 128`，列方向分为 `128 + 128 + 1`。
关闭时三个 `tl.where` 分别内联了条件，开启时先算 `tmp1_valid` 再复用。
两版 `.ttir` 第 58 行都只有一次 `arith.andi` 生成 `%tmp0_48`，第 70–72 行都使用它。

```mlir
        %tmp1_mean_57 = arith.select %tmp0_48, %tmp1_mean_next_56, %tmp1_mean : tensor<1x16x128xi1>, tensor<1x16x128xf32> loc(#loc100)
        %tmp1_m2_58 = arith.select %tmp0_48, %tmp1_m2_next, %tmp1_m2 : tensor<1x16x128xi1>, tensor<1x16x128xf32> loc(#loc101)
        %tmp1_weight_59 = arith.select %tmp0_48, %new_weight, %tmp1_weight_39 : tensor<1x16x128xi1>, tensor<1x16x128xf32> loc(#loc102)
```

上面三个选择分别更新均值、M2、计数。共用条件后，仍要分别选出三个状态的值。
两版 `.ttir` 全文都含 9 处 `arith.select`，`.ttadapter` 都含 6 处。
两份 `.ttadapter` 的 SHA-256 均以 `4603e3ec` 开头，逐字节相同。
这说明本例没有通过显式复用再省掉两次设备判断。

多轴整块的 `var_512` 则连两个轴的边界条件都可以去掉。
它的两个归约轴分别满足 `32 % 16 == 0` 和 `512 % 256 == 0`。原第 58–61 行的两个比较、
一次逻辑或和一个分支被消除，输入拷贝从动态的 `1×?×?` 变为固定的 `1×16×256`。

</details>

### 标量时间少了 9.6540 µs，为什么整核没有快这么多

LN 8192 的 profiler 结果如下。前两列为各版本中位数，Δ 单独对 72 组配对差取中位数，
所以不一定等于前两列直接相减。单位均为 µs。

| 指标 | `off_mask` | `on` | 配对 Δ | Δ 的 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| AIV 标量处理 `aiv_scalar_time` | 30.0785 | 20.3585 | **+9.6540** | [+9.5680, +9.7945] |
| AIV 向量计算 `aiv_vec_time` | 88.5680 | 88.4625 | +0.0490 | [−0.0270, +0.1855] |
| AIV 数据搬入 `aiv_mte2_time` | 341.1530 | 341.5170 | −0.5325 | [−0.9830, +0.3130] |
| 设备 kernel `Duration` | 373.7580 | 373.9060 | **−0.1440** | [−0.5540, +0.3130] |

AIV 是向量核。标量控制、向量计算和数据搬入可以并行，三个时间不能相加。
边界控制减少与标量时间下降吻合。搬入时间仍约 341 µs，接近整核的 374 µs，输入和输出的有效数据量也未减少。
这支持“部分标量工作与搬运重叠”的解释。仅凭这些指标还不能确定每条指令的耗时或证明带宽已饱和。

其他用例也要区分这两个指标。`instancenorm` 和 `var_512` 的标量时间分别节省
**0.1520 µs** 和 **0.2220 µs**，对应设备总时间差为 −0.0180 µs 和 +0.0225 µs。
`batchnorm` 虽然少了两处条件分支，标量差 +0.0315 µs 的区间仍包含 0。

<a id="full-path"></a>

### 为什么不能把 19.4045 µs 算作本次 PR 的收益

在这个分支，[整块判定][branch-full]还决定[是否使用统一计数和分块中心矩][moments]。所有位置每轮都有效时，
各位置的计数相同，可以用一个标量记录已处理的块数。单 R 轴的行向量化路径还会先在块内求均值和 M2，
然后逐行合并。以 LN 8192 为例，原来跨块保留的均值、M2 和计数各为 `[2,4096]`，
现在均值和 M2 各为 `[2,1]`，计数是一个标量。即使在主实验中切到 `off_mask`，这种统计方式仍然生效。

补充对照 `off_full_path` 让 `_welford_full_tiles_condition()` 直接返回 `None`。
这会同时改变静态 R 长度生成、掩码、计数和部分用例的合并方法，保留多轴条件命名。
以下是独立配对测量，`on` 的采样与主表不同。时间均为 µs。

| 用例 | 关闭整块路径 | 开启整块路径 | 配对 Δ | Δ 的 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| LN 8192 | 393.5000 | 374.0720 | **+19.4045** | [+18.4775, +20.2560] |
| `batchnorm` | 7.7790 | 5.3925 | **+2.2575** | [+2.1935, +2.4175] |
| `instancenorm` | 26.9775 | 20.8530 | **+6.1200** | [+5.9685, +6.3625] |
| `var_512` | 10.4435 | 5.8080 | **+4.6585** | [+4.5835, +4.6815] |
| LN 4544，固定每块 1 行 | 15.6575 | 57.5880 | **−41.9555** | [−42.1365, −41.8235] |

这组数据支持优先研究统计方法与分块的配合。它不能单独量出统一计数、分块合并或 51564 各自占多少。
尤其是 LN 4544，关闭整块路径后每块 2 行超出片上缓冲区（UB）容量，补测把两侧都固定为 1 行。
分支正常选中 2 行时为 **7.4230 µs**。不能把 1 行配置的回退外推到默认分块，也不能用 2 行对 1 行估算 PR 收益。

<details markdown="1">
<summary>展开查看后续可以单独验证的三个问题</summary>

1. **先检查整块路径的分块选择。** 对 LN 4544 单独核对 1 行、2 行的 UB 占用和实际搬运方式。
   同配置可编译时，分别切换统一计数和分块合并，保留自动选优结果作参照。现有数据还无法解释 1 行配置慢的具体原因。
2. **对 LN 8192 优先检查输入的第二次读取。** `on` 的 `.ttadapter` 第 37、63 行分别读取两块输入做统计，
   第 103 行在输出循环再次读取。按 `4×2048×8192×4` 字节估算，第二遍逻辑读取为 256 MiB，
   本次未采集 L2 命中率，无法据此推算外部内存流量。可以缩小行块以尝试片上复用，
   对比现有两遍读取的耗时，同时检查 UB 容量和并行度。
3. **把尾块单独处理。** LN 5036 的第 103–154 行在同一个输出循环中处理全部 5 块，
   第 113 行每轮都检查有效宽度。可让前 4 块固定宽度，只给最后 940 列保留保护。
   LN 8191 同理拆成 7 个整块和 1023 列，仍需保护最后不满 6 行的行块。先仅改输出循环，
   确认整块内动态切片消失且设备时间下降，再考虑动统计循环。尾块不能把填充值计入样本数。

</details>

<a id="a5-comparison"></a>

## 附录四　联合对照与实验设置

两项独立 PR 都基于 `530ca48d9d`。在 [`perf/welford_upper_4096`][branch] 的 [`4f2f9c8862`][perf-rev] 上，
两个 PR 的头提交均不在该提交的祖先中。该分支通过下列提交实现了相应功能。
[PR 51565 专文][rsqrt]另列了行级 `rsqrt` 的设备耗时、逐例编译差异和 后端代码。

| 独立 PR | 目标分支对应实现 | 主实验如何关闭 |
| --- | --- | --- |
| [51564][pr] · [`7880f4412e`][commit] | [P3 整块掩码][p3]、[P4 条件复用][p4] | `off_mask` 关闭 R 掩码常量化、状态直取和条件复用 |
| [51565][pr65] · [`308cf85ccb`][head65] | [P5 归一化算术外提][p5] | `off_rsqrt` 在写入 `prefix` 前将 `invariant` 设为 `False` |


<details markdown="1">
<summary>展开查看 51564、51565 分别关闭和同时关闭的全部结果</summary>

`on` 使用分支原实现，`off_both` 同时应用两项关闭操作。四个版本都保留[静态 R 长度][static]、
[外层行掩码处理][branch-guard]与整块统计方法。下表的三列 Δ 分别取 `off_mask`、`off_rsqrt`、
`off_both` 与同组 `on` 的耗时差中位数，正值表示开启后省时。单位均为 µs。

| 用例 | 输入 shape | R 长度 / 每块长度 | on | Δ 51564 | Δ 51565 | Δ 两项 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| LN 5036 | 384×5036 | 5036 / 1024 | 14.4055 | +0.0190 | −0.0085 | −0.0375 |
| LN 8191（`tail_block`） | 2×4096×8191 | 8191 / 1024 | 498.2210 | +0.0665 | +0.3400 | +0.2775 |
| LN 8192（`layernorm`） | 4×2048×8192 | 8192 / 4096 | 373.9060 | −0.1440 | +0.0275 | −0.0435 |
| `instancenorm` | 8×64×80×80 | 6400 / 256 | 21.1715 | −0.0180 | −0.0765 | −0.0035 |
| LN 4544 | 384×4544 | 4544 / 4544 | 7.4230 | −0.0540 | −0.0805 | −0.1180 |
| LN 8976 | 199×8976 | 8976 / 8976 | 6.6490 | +0.1325 | +0.0170 | −0.0510 |
| `batchnorm` | 32×64×16×16 | 32×256 / 32×128 | 5.3730 | −0.0545 | +0.0010 | −0.0800 |
| `groupnorm_large` | 8×256×16×16 | 8192 / 4096 | 7.5840 | −0.0495 | −0.0285 | +0.0290 |
| `full_reduction` | 2×4096 | 8192 / 1024 | 3.0590 | −0.0030 | −0.0025 | +0.0030 |
| `var_257`（补充） | 16×8×257 | 16×257 / 16×128 | 4.8045 | −0.0030 | −0.0065 | +0.0045 |
| `var_512`（补充） | 32×64×512 | 32×512 / 16×256 | 5.7940 | +0.0225 | −0.0180 | +0.0025 |

LN 表示 LayerNorm，R 表示归约轴，一块是一次循环处理的元素范围。
LN 4544、5036 对应 [qianchuan_v4952 的 M384 两例][qian]，LN 8976 对应
[ad_noc_ecom_cvr_lrm_v71 的 M199 用例][ad]。这三例输入为 FP16，其余为 FP32。
其余原脚本用例见[基础归一化和全归约][perf-basic]、[大均值尾块][tail]。
两例补充测试均执行 `torch.var_mean(x, dim=(0, 2), correction=0)`。

**33 个设备耗时差的 95% 置信区间都包含 0**。例如 LN 8191 的外提的配对节省量为 0.3400 µs，
但区间为 [−0.7830, +1.1530] µs，且两个版本的 `.ttadapter` 逐字节相同。
[设备统计表][device] 给出每个版本的中位数、分轮结果和区间。[编译对照表][adapter] 给出完整用例名、
分块、哈希、循环位置和操作计数。11 个用例共 12 个 kernel，GroupNorm 单独生成了归约和逐元素两个 kernel。

**四个版本的 `.ttadapter` 全都相同的有 5 例**，即 LN 5036、LN 8191、`groupnorm_large`、
`full_reduction` 和 `var_257`。逐项比较时，无论另一项开关处于什么状态，51565 改变文件的都是同样
4 例，51564 改变文件的都是同样 5 例。两篇专文逐项对照时，另一项均保持开启。

</details>

### 实验环境、计时和精度

- **环境**　2026-12-14，NPU_A5 容器，Ascend950PR_9579，物理卡 0 映射为逻辑卡 0。
  Conda `pta_213_case`，Python 3.11.15，PyTorch 2.13.0+cpu，torch_npu 2.13.0.dev20261129，
  Triton Ascend 3.6.0，CANN 9.3.0-beta.1。独立加载目标提交的 `torch_npu/_inductor`。
- **生成**　复用 [test_welford_norm_perf_npu.py][perf-script] 的输入和 forward，固定种子 42。
  `TORCHINDUCTOR_NPU_BACKEND=default`、`TORCHINDUCTOR_ENABLE_WELFORD=1`、
  `TORCHINDUCTOR_ENABLE_LAYERNORM_V4=0`。仅两例补充测试关闭 persistent 和 split reduction。
  各版本沿用 `on` 自动选中的分块与启动参数。主实验全程启用 Welford。
- **文件**　用 `output_code_0.py` 里 `async_compile.triton` 的源码匹配实测缓存，再沿
  `.ttir` 的源码位置找到同目录的 `.ttadapter`。逐字节比较原文件，不消除变量名和空白差异。
  [编译对照表][adapter] 的 `same_as_on` 后缀列中 1 表示相同，0 表示不同。DSL 行号从内嵌源码首行计，
  与整个 wrapper 的行号不同。`.ttadapter` 是中间表示，文件相等本身不能证明最终二进制相等。
- **计时**　预热后在同一进程中对相同输入随机交错执行各版，每轮 24 组，共 3 轮。
  使用 `torch_npu.profiler` 的 `PipeUtilization`，按 HostToDevice 关联到
  `kernel_details.csv`，将一次 forward 中各 kernel 的 `Duration(us)` 相加，不计主机时间和编译。
  GroupNorm 的两个 kernel 分开记录，主表取总和，归约单独耗时见 [设备统计表][device] 的 `Welford` 行。
- **统计与精度**　对 72 个配对差有放回重采样 4000 次，取中位数分布两端各 2.5% 的分位点。
  FP32 用 `atol=1e-4, rtol=1e-3`，FP16 用 `atol=3e-3, rtol=2e-3`。除 LN 8191 外，
  主实验其余 10 例均通过数值对照。结论仅覆盖这些形状、编译版本与所选分块。

<a id="accuracy"></a>

**精度例外。** [LN 8191][tail] 使用 `10000 + randn` 的输入，四个主实验版本之间最大绝对差为 0，
但与 eager 相比最大绝对差约 **0.0007555**，约 **2.08%** 元素超过本次 FP32 校验阈值。
复测时仅对该例允许 `on` 在最大绝对差不超过 `8e-4` 时继续计时，其余三版逐一与 `on` 比较。
该例保留性能数据，未计入精度通过。现有结果无法把该偏差归因于这两个开关。

当前脚本的 [`WELFORD_COLLECT_TTADAPTER=1`][collector] 用于收集最终选中分块的产物。
该开关不会自动生成 `off_mask`、`off_rsqrt`、`off_both` 或 `off_full_path`，复测时需要按上述条件分别构造对照。

[回到正文](#design) · [设备计时明细][device] · [后端操作计数][adapter]

[capture]: https://github.com/limbochao/torch-learn/blob/f7449dfb4d51cdee5b39355c9c6d11cf1df48960/docs/notes/compiler/codegen/welford-pr51564-design-and-validation.md#L856-L866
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
[upper]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L486
[numels]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L2619
[collect]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4364
[setup]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4568
[layout]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4601
[emit]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4964
[where]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4665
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
[moments]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4499
[parent]: https://gitcode.com/Ascend/pytorch/pull/51190/diffs
[proof-origin]: https://gitcode.com/luqichao/pytorch_new/commit/3cae74a44c14d2ea9e0f4ab37451bab06c0a50fc
[where-origin]: https://gitcode.com/luqichao/pytorch_new/commit/d60bd7778cefc80b1b06ba76b6973a45f0c8cd4d
[recorder]: https://github.com/limbochao/torch-learn/blob/0e5c525733ed3cad0476e1a1c542f87549d181b9/scripts/tools/autotune_tiling.py#L44
[rsqrt]: welford-rsqrt-pr51565.html
[branch]: https://gitcode.com/luqichao/pytorch_new/tree/perf/welford_upper_4096
[pr65]: https://gitcode.com/Ascend/pytorch/pull/51565
[head65]: https://gitcode.com/luqichao/pytorch_new/commit/308cf85ccbf86762b43175b12c41ab1c82b3e576
[p5]: https://gitcode.com/luqichao/pytorch_new/commit/3ec87f688db867570ebe5d3143b0af957b104f7d
[static]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L2721
[tail]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L506
[qian]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L2625
[ad]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L2702
[branch-mask]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L522
[branch-where]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4970
[branch-share]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4892
[branch-full]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4331
[perf-basic]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L317
