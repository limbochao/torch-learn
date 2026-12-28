---
title: 动态 shape 符号用例剩余 29 条非 P0 问题逐项排查（校验位置与正常调用链）
---

# 动态 shape 符号用例剩余 29 条非 P0 问题逐项排查

本文针对[动态 shape 符号用例（重构版）37 条失败审查](index.md)中除 2 个 P0（8 条）之外的**剩余 29 条用例**（25 条 P2 防御项 + 4 条 Invalid 用例），按类别逐项记录：

1. **当前出问题的点是什么**（精确到 `torch_npu/_inductor` 源码与具体表现）；
2. **这个输入在哪里有校验 / 约束**（上游 PyTorch、Inductor IR 或 `torch_npu` 入口的校验点）；
3. **实际从什么位置正常调用，为什么不会有这种输入**（完整生产调用链与不变量）。

> 源码行号基于 `pytorch_ascend` `origin/master`（`c716a65bc4`）核对。

---

## 一、总览（29 条非 P0 用例）

| 序号 | 分级 | 类别 | 条数 | 被测目标函数 | 核心结论 |
| ---: | --- | --- | ---: | --- | --- |
| 1 | P2 | 类别 3（R4） | 2 | `NPUAxisAnalyzer.analyze_expression` | 零除数/零模数上游构造期即拦截，`build_best_plan` 已有捕获 |
| 2 | P2 | 类别 4（R5） | 1 | `bind_indirect_axes` | 仅 `_collect_access_strides` 调用，同源 `CoordinatePlan` 保证 `len(variables) >= len(coordinates)` |
| 3 | P2 | 类别 5（R6） | 1 | `DeferredNpuTritonCallWrapper._generate_grouped_group_id` | `build_group_representatives` 恒产正整数 `group_id_count >= 1`，不会为 `None` |
| 4 | P2 | 类别 6（R3） | 8 | `SplitTiling.build_execution` | 生产唯一调用点根本不传 `vector_blocks`/`program_blocks` override |
| 5 | P2 | 类别 7（R6） | 6 | `DeferredNpuTritonCallWrapper._generate_grouped_selection` | `build_grouped_launch_policy` 保证 `grid_target >= 1` 并校验 `block_sub > 0` |
| 6 | P2 | 类别 8（R3） | 2 | `SplitTiling.build_roots` | 唯一调用点前已由 `build_best_plan(..., root_limits=(6, 2))` 门禁拦截 |
| 7 | P2 | 类别 9（R3） | 1 | `SplitTiling.build_roots` | PyTorch/FakeTensor/`ShapeEnv` 与 Inductor IR 契约保证 extent 非负 |
| 8 | P2 | 类别 10（R6） | 4 | `DeferredNpuTritonCallWrapper._generate_grouped_group_id` | `SplitTiling` 恒产严格递增正整数 `buckets`，且校验应前置在 `symbolic_grouping` 层 |
| 9 | Invalid | 类别 1（R3，`sum_with_*`） | 2 | `_low_axis_ids` | 断言 `()` 与 `selected = low - high or low` 及已通过基线用例自相矛盾 |
| 10 | Invalid | 类别 11（R5） | 2 | `analyze_access_strides` | 生产链路经 `bind_indirect_axes` 完整登记 `indirect_vars`，人为置空 `{}` 与动态 shape 符号不可区分 |

---

## 二、P2 防御项逐类排查（25 条）

### 1. 类别 3（R4，2 条）：`NPUAxisAnalyzer.analyze_expression` 零除数 / 零模数异常类型

- **涉及用例**：
  - `test_zero_divisor_failure_is_catchable_by_planning_contract`（`FloorDiv(x, Integer(0), evaluate=False)`）
  - `test_zero_modulus_failure_is_catchable_by_planning_contract`（`ModularIndexing(x, Integer(1), Integer(0))`）
- **当前出问题的点**：
  - `torch_npu/_inductor/codegen/axis_analysis.py:570-578` 在 `_rewrite_expression` 中检测到 `FloorDiv` / `ModularIndexing` 的除数或模数为 `0` 时，调用 `self._fail("DISPROVEN", "P3", "zero divisor or modulus in a reachable index", expr=expr)`（`:597-602`），抛出私有异常 `_CannotAnalyze(Exception)`（`:88-91`）。
  - `_CannotAnalyze` 直接继承 `Exception`，不是 `ValueError` / `CannotPlanAccess` / `CannotPlanRoots`，用例直接调用 `NPUAxisAnalyzer.analyze_expression` 时认为无法按公开规划契约捕获。
- **这个输入在哪里有校验**：
  1. **SymPy / PyTorch 表达式构造期**：`torch.utils._sympy.functions.FloorDiv.eval(base, divisor)` 与 `ModularIndexing.eval(base, divisor, modulus)` 在除数或模数为 `0` 时直接抛 `ZeroDivisionError`。用例必须显式传 `evaluate=False` 才能绕过构造校验拼出 `FloorDiv(x, 0)`。
  2. **构图与 lowering 阶段**：PyTorch FakeTensor / meta 执行与 `ShapeEnv` 在构图期对除零操作直接抛 `ZeroDivisionError`；`LoopBody` 仅生成合法张量的正 stride/extent 索引；空 domain（`numel == 0`）在 `NPUAxisAnalyzer._collect_node_domains`（`axis_analysis.py:639-650`）已提前拦截。
  3. **NPU 规划边界捕获**：`NPUAxisAnalyzer.build_best_plan`（`axis_analysis.py:1486-1487`）外层 `try / except _CannotAnalyze` 会捕获 `_CannotAnalyze` 并返回 `AnalysisDiagnostic`，随后 `NPUScheduling._coordinate_plan`（`scheduling.py:395-398`）统一转为 `UnsupportedLinearSchedule`。
- **实际从什么位置正常调用，为什么不会有这种输入**：
  - 正常入口是 `NPUScheduling._coordinate_plan`（`scheduling.py:391-398`）→ `NPUAxisAnalyzer.build_best_plan`（`axis_analysis.py:1408-1487`），其中 `_CannotAnalyze` 已被内部消化为 `AnalysisDiagnostic`。
  - 其余三处调用 `analyze_expression` 的位置——`access_facts.py:396-397`（`collect_access_facts`）、`kernel_analysis.py:67-73`（`IndexAnalysis._bind_address`）、`loop_body.py:131-138`（`_CaptureIndexing._simplify`）——全部运行在 `_coordinate_plan` 通过之后的已重写/已验证 `LoopBody` 上，不会出现零除数或零模数索引。

---

### 2. 类别 4（R5，1 条）：`bind_indirect_axes` 坐标与变量不等长静默截断

- **涉及用例**：
  - `test_bind_indirect_axes_must_not_silently_drop_unmatched_coordinate`（`mapping.new_iter_vars=(x, y)`，`variables=(x,)`）
- **当前出问题的点**：
  - `torch_npu/_inductor/codegen/access_facts.py:61-76` 中第 63 行写为 `roots = dict(zip(coordinates, variables))`，没有加 `strict=True`（第 67 行对 `indirect_bindings` 与 `installed_symbols` 已有 `strict=True`）。
  - 当手工传入 `len(variables) < len(coordinates)` 时，尾部坐标 `y` 会被 `zip` 静默丢弃，导致第 71 行 `{roots[s] for s in symbols if s in roots}` 返回空集合 `frozenset()`。
- **这个输入在哪里有校验**：
  - `coordinates` 与 `variables` 来自同一份 `CoordinatePlan`（由 `NPUAxisAnalyzer.build_best_plan` 在 `axis_analysis.py:891-1019` 统一生成）。
  - `build_best_plan` 保证每个节点的 `mapping.new_iter_vars + mapping.new_reduce_vars` 要么等于完整的 `spatial_symbols + reduction_symbols`（归约节点或归约区内的 pointwise 节点），要么等于前缀 `spatial_symbols`（归约后 pointwise 节点）。
  - `SplitTiling.build_roots`（`split_tiling.py:953-973`）为 `plan.kernel_ranges[0]`（spatial）和 `plan.kernel_ranges[1]`（reduction）一一生成 `RootPlan`，且轴数量已在 `build_best_plan` 受 `root_limits=(6, 2)` 约束，因此 `len(roots) == len(spatial) + len(reduction)`。
- **实际从什么位置正常调用，为什么不会有这种输入**：
  - 生产代码全仓仅有 **1 处**调用：`SplitTiling.execution_for_schedule`（`split_tiling.py:886-949`）→ `SplitTiling.select_axes`（`split_tiling.py:846`）→ `_select_reduction_layout`（`split_tiling.py:585`）→ `_collect_access_strides`（`split_tiling.py:108-116`）。
  - `_collect_access_strides` 传入的 `variables = tuple(root.index for root in accesses.roots)` 长度恒为 `len(spatial) + len(reduction)`，而 `by_name[node.get_name()]` 来自同一 `CoordinatePlan`，恒满足 `len(variables) >= len(coordinates)` 且按位置一一对应，不会出现 `variables` 比 `coordinates` 短的输入。

---

### 3. 类别 5（R6，1 条）：`_generate_grouped_group_id` 对 `group_id_count=None` 抛 `TypeError`

- **涉及用例**：
  - `test_cpp_wrapper_must_not_crash_on_absent_group_id_count`（篡改 `plan["group_id_count"] = None`）
- **当前出问题的点**：
  - `torch_npu/_inductor/codegen/cpp_wrapper_npu.py:250` 执行 `group_id_count = int(grouped_plan.get("group_id_count", 0))`。
  - 当 key 存在但值为 `None` 时，`dict.get` 返回 `None`，`int(None)` 抛出 `TypeError`（而 Python 侧 `NPUSymbolicGroupedAutotuner._resolve_group_id` 在 `triton_heuristics.py:2713-2717` 判了 `if group_id_count is not None`）。
- **这个输入在哪里有校验**：
  - `build_group_representatives`（`torch_npu/_inductor/runtime/symbolic_grouping.py:346-348, 362`）通过累乘 `len(buckets) + 1` 计算 `group_id_count`，结果恒为 `>= 1` 的正整数，绝不会是 `None`。
  - `_triton_config_npu_index_grouped`（`triton_heuristics.py:3626, 3661, 3736`）在构建 plan 时直接执行 `range(group_id_count)`，如果为 `None` 在 autotune 阶段早就失败。
  - `NPUSymbolicGroupedAutotuner.__init__`（`triton_heuristics.py:2523`）同样要求 `group_id_count` 为有效整数（用于 `range(self.candidate_plan["group_id_count"])`）。
- **实际从什么位置正常调用，为什么不会有这种输入**：
  - `_generate_grouped_group_id` 在生产代码全仓仅有 **1 处**调用：`CppWrapperNpu.generate()` → `DeferredNpuTritonCallWrapper.generate()`（`cpp_wrapper_npu.py:115-148`）→ `generate_grid()`（`cpp_wrapper_npu.py:411`）。
  - 传入的 `grouped_plan` 来自 `CudaKernelParamCache.get(self.kernel_name)`（`cpp_wrapper_npu.py:76`），由 `triton_heuristics.py:3571-3777`（`_triton_config_npu_index_grouped`）生成并经 `NPUSymbolicGroupedAutotuner` 缓存写入，其中 `group_id_count` 恒为正整数。用例是用 `object.__new__(DeferredNpuTritonCallWrapper)` 跳过初始化并手工注入 `group_id_count=None` 构造出来的。

---

### 4. 类别 6（R3，8 条）：`SplitTiling.build_execution` 未校验非法 `vector_blocks` / `program_blocks`

- **涉及用例**：
  - `test_build_execution_rejects_invalid_vector_block`（`0`、`-4`、`2.5`、`"oops"`，4 条）
  - `test_build_execution_rejects_invalid_program_block`（`0`、`-2`、`1.5`、`"oops"`，4 条）
- **当前出问题的点**：
  - `torch_npu/_inductor/codegen/split_tiling.py:995-1010` 中 `build_execution` 的 docstring 注明 *"Per-axis overrides are positive integers or positive integer symbols"*，但实现仅做了 `sympy.sympify(b)`（`:1009-1010`），未校验正整数/正整数符号，因此静默接受了 `0`、负数、浮点数和任意字符串（`"oops"` 被 sympify 成无假设的 `Symbol('oops')`）。
- **这个输入在哪里有校验**：
  - 实际运行时的具体 block/tile 数值并不通过 `build_execution` 传入，而是由 `TileGenerator`（`torch_npu/_inductor/runtime/tile_generator.py`）和 `ComboTileGenerator`（`runtime/combo_tile_generator.py`）在 autotune / config 阶段生成正整数 `XBLOCK` / `XBLOCK_SUB`。
  - `build_execution` 自身在缺省路径下只合成带 `integer=True, positive=True` 假设的 `sympy.Symbol`（`:1021-1025, 1040-1044`）或复用 `root.extent`（`:1037-1038`）。
- **实际从什么位置正常调用，为什么不会有这种输入**：
  - 生产代码全仓仅有 **1 处**调用：`SplitTiling.execution_for_schedule`（`split_tiling.py:949`），代码为 `execution = cls.build_execution(roots, selection)`，**根本不传 `vector_blocks` 和 `program_blocks`**（两者始终取默认空元组 `()`）。
  - 只有单测才会显式传这两个关键字参数，因此生产链路永远不会出现 `0` / 负数 / 浮点 / 字符串 override。

---

### 5. 类别 7（R6，6 条）：`_generate_grouped_selection` 未校验非正 `grid_target` / `block_sub`

- **涉及用例**：
  - `test_cpp_wrapper_must_reject_non_positive_grid_target`（`0`、`-1`、`-8`，3 条）
  - `test_cpp_wrapper_must_reject_non_positive_block_sub`（`0`、`-1`、`-32`，3 条）
- **当前出问题的点**：
  - `torch_npu/_inductor/codegen/cpp_wrapper_npu.py:335-339` 直接把 `int(policy['grid_target'])` 和 `int(rule['block_sub'])` 拼进 C++ 调用 `resolve_grouped_runtime_block(axis_arg, grid_target, block_sub)`；生成的 lambda（`:274-291`）也没有对 `expected_grid <= 0` 或 `block_sub <= 0` 做检查，传入非正值会生成含除零或负除数的 C++ 代码。
- **这个输入在哪里有校验**：
  1. **`build_grouped_launch_policy`（`triton_heuristics.py:3856-3978`）构造期保证**：
     - `grid_target`：非 grid 主轴分支硬编码为 `1`（`:3868-3884`）；open bucket 为 `max(1, npu_num_vector_core // prior_programs)`（`:3931-3932`）；closed bucket 为 `max(1, ceildiv(primary_axis_numel, primary_static_block))`（`:3933-3939`），三种分支均保证 `grid_target >= 1`。
     - `block_sub`：在 `triton_heuristics.py:3926-3930` 显式校验 `if primary_block_sub <= 0: raise RuntimeError(...)`（同函数 `:3912-3915` 也校验 `primary_static_block <= 0`）。
  2. **Python 运行时校验**：`resolve_grouped_runtime_block`（`triton_heuristics.py:3981-3996`）在执行时也显式检查 `expected_grid <= 0` 和 `block_sub <= 0` 并抛 `ValueError`。
- **实际从什么位置正常调用，为什么不会有这种输入**：
  - 生产代码全仓仅有 **1 处**调用：`DeferredNpuTritonCallWrapper.generate_grid()`（`cpp_wrapper_npu.py:412-417`）。
  - `grouped_plan["policies"]` 由 `_triton_config_npu_index_grouped`（`triton_heuristics.py:3687-3696`）调用 `build_grouped_launch_policy` 构造，并先经过 autotune 阶段缓存到 `CudaKernelParamCache`。正常路径下不会产生 `grid_target <= 0` 或 `block_sub <= 0`。
  - *补充*：修复 P0-2 时可顺手在 `_generate_grouped_selection` 补上 `grid_target <= 0` / `block_sub <= 0` 校验，低成本与 Python 侧对齐。

---

### 6. 类别 8（R3，2 条）：`SplitTiling.build_roots` 超 `root_limits` 静默截断

- **涉及用例**：
  - `test_build_roots_rejects_spatial_axes_beyond_root_limits`（7 个 spatial 轴）
  - `test_build_roots_rejects_reduction_axes_beyond_root_limits`（3 个 reduction 轴）
- **当前出问题的点**：
  - `torch_npu/_inductor/codegen/split_tiling.py:790-792` 定义 `spatial_prefixes = ("w", "v", "t", "z", "y", "x")`、`reduction_prefixes = ("r0_", "r1_")`、`root_limits = (6, 2)`。
  - `build_roots`（`split_tiling.py:952-973`）计算 `spatial_prefixes[len(spatial_prefixes) - len(spatial) :]` 和 `reduction_prefixes[: len(reduction)]`，再与 `_logical_axes(plan)` 做无 `strict=True` 的 `zip`（`:972`）：
    - 当 spatial 轴为 7 个时，`6 - 7 = -1`，负切片 `spatial_prefixes[-1:]` 回绕为 `("x",)`（长度 1），静默截断成 1 个 root；
    - 当 reduction 轴为 3 个时，`reduction_prefixes[:3]` 长度为 2，静默丢弃第 3 个 reduction 轴。
- **这个输入在哪里有校验**：
  - `NPUScheduling._coordinate_plan`（`torch_npu/_inductor/codegen/scheduling.py:391-398`）将 `root_limits=SplitTiling.root_limits`（即 `(6, 2)`）传入 `NPUAxisAnalyzer.build_best_plan`。
  - `build_best_plan` 在两条路径都强制执行该门禁：
    - 无投影路径（`axis_analysis.py:1477-1482`）：若任一组轴数超过 `root_limits`，直接 `self._fail("UNSUPPORTED", "root_rank", "original axes exceed the Root limits")`；
    - 有投影路径（`axis_analysis.py:1228, 1301-1305, 1383-1388`）：`_region_options` 与 `_select_layout` 按 `limits[role]` 剪枝，找不到满足限制的布局则 `self._fail("UNSUPPORTED", "root_rank", "no projection-driven layout fits the Root limits")`。
  - 失败时 `build_best_plan` 返回 `AnalysisDiagnostic`，`_coordinate_plan`（`scheduling.py:395-398`）直接抛出 `UnsupportedLinearSchedule`，不会进入 `build_roots`。
- **实际从什么位置正常调用，为什么不会有这种输入**：
  - `SplitTiling.build_roots` 在生产代码全仓仅有 **1 处**调用：`NPUScheduling._coordinate_plan`（`scheduling.py:402`），紧跟在 `build_best_plan(..., root_limits=SplitTiling.root_limits)` 校验通过之后。
  - 正常调用链（`_schedule_source` / `_plan_combo_partitions` / 融合探测 → `_coordinate_plan` → `build_roots`）不可能传入超过 `(6, 2)` 的 `CoordinatePlan`。

---

### 7. 类别 9（R3，1 条）：`SplitTiling.build_roots` 未拒绝负 spatial extent

- **涉及用例**：
  - `test_build_roots_rejects_negative_spatial_extent`（手工构造 `spatial=(-4,), reduction=(4,)`）
- **当前出问题的点**：
  - `SplitTiling.build_roots`（`split_tiling.py:974-992`）仅对 `reduction_roots` 检查 `analyzer._positive_integer(extent)`，对 `spatial` root 没有做非负校验，因此手工构造的 `spatial=(-4,)` 被静默放行。
- **这个输入在哪里有校验**：
  1. **PyTorch / FakeTensor / `ShapeEnv` 入口**：张量维度必须是非负整数，负 shape 在构图/FakeTensor 阶段直接报错；`ShapeEnv` 给动态符号维度赋予非负值域，Inductor `SchedulerNode.get_ranges()` 只产出非负整数或非负 `SymInt` extent。
  2. **`NPUAxisAnalyzer._collect_node_domains`（`axis_analysis.py:633-650`）**：明确依赖并注释了 Inductor IR 的非负契约（*"Original extents are nonnegative integers under the Inductor IR contract"*），并在 `:639-650` 拦截 `numel == 0` 的空 domain；而拆分产生的新轴在 `axis_analysis.py:868, 1088, 1205` 均要求 `self._positive_integer(...)`。
- **实际从什么位置正常调用，为什么不会有这种输入**：
  - 唯一生产调用点同样是 `NPUScheduling._coordinate_plan`（`scheduling.py:402`），传入的 `CoordinatePlan.kernel_ranges` 源自通过 Inductor IR 和 `build_best_plan` 的合法节点范围，不会出现 `-4` 这类负 extent。
  - *注意*：若按 P2 补充防御校验，只能拒绝 `extent < 0`，不能误拒合法的 `extent == 0`（空 tensor）。

---

### 8. 类别 10（R6，4 条）：`_generate_grouped_group_id` 未校验非法 `buckets` 边界

- **涉及用例**：
  - `test_cpp_wrapper_must_reject_invalid_bucket_boundaries`（`(64, 32)`、`(32, 32)`、`(-4, 32)`、`(0, -8)`，4 条）
- **当前出问题的点**：
  - `torch_npu/_inductor/codegen/cpp_wrapper_npu.py:229-242` 中 `_generate_grouped_group_id` 只是 `bucketize()` 的薄 C++ 翻译层，直接把 `buckets` 依次展开成 `if / else if / else` 链，既不校验严格递增也不校验正数，导致如 `(64, 32)` 会生成不可达分支 `else if (grouped_feature_0 <= 32)`。
  - 此外，同模块 `_generate_grouped_selection`（`cpp_wrapper_npu.py:258-359`）根本不读 `group_features`/`buckets`；在 Python 侧，`GroupFeatureSpec`、`bucketize()` 和 `build_group_representatives()`（`symbolic_grouping.py:226-234` 只校验非空）也没有在入口显式校验单调递增与正性。如果确实需要防御，校验层应放在 `symbolic_grouping.py` 而非下游 C++ 发射器。
- **这个输入在哪里有校验 / 保证**：
  - 所有真实的 `buckets` 均由 `SplitTiling`（`torch_npu/_inductor/codegen/split_tiling.py`）内部静态表或单调构造器产生：
    - 固定正递增表：`_REDUCTION_BUCKETS = (8192,)`（`:1236`）、`_OUTER_BUCKETS = (256,)`（`:1237`）、`_FULL_REDUCTION_BUCKETS = (64, 256, 1024, 4096, 8192)`（`:1266`）、`_outer_buckets_with_static_axes`（`:1251-1253`）及 elementwise/broadcast/transpose 默认表（`:1437, 1446, 1455`）；
    - 动态缩放与插值：`_scale_buckets_by_static_factor`（`:1285-1298`，乘以 `static_factor > 1` 保持严格递增正数）、`_default_dynamic_axis_feature`（`:1352-1368`）经过 `_add_wide_group_midpoints`（`:775-785`）执行 `sorted({int(boundary) for boundary in boundaries})` 去重并升序排列。
  - 即使构造异常负边界，后续 `build_group_representatives` 在 `required_storage_numel`（`symbolic_grouping.py:433-434`）或 `aligned_symbolic_value`（`:247`）也会产生非法负维度或不可达 group。
- **实际从什么位置正常调用，为什么不会有这种输入**：
  - 正常链路：`SplitTiling._build_grouped_meta`（`split_tiling.py:1612-1660`）→ `_build_group_features`（`split_tiling.py:1378-1461`）→ `NPUTritonKernel.create_inductor_meta`（`triton.py:1008-1024`）→ `_triton_config_npu_index_grouped`（`triton_heuristics.py:3571-3777`）→ `CudaKernelParamCache` → `DeferredNpuTritonCallWrapper.generate_grid`（`cpp_wrapper_npu.py:411`）→ `_generate_grouped_group_id`。
  - 全链路中 `buckets` 均为 `SplitTiling` 内部生成的严格递增正整数元组，不接受用户外部输入；只有手工篡改 `grouped_plan["group_features"]` 直调 `_generate_grouped_group_id` 才会出现逆序、重复或负边界。

---

## 三、Invalid 用例逐类排查（4 条）

### 9. 类别 1（R3，2 条）：`sum_with_modular` 与 `sum_with_floordiv` 单轴断言 `()`

- **涉及用例**：
  - `test_projected_or_nonlinear_term_must_not_be_low[sum_with_modular]`（`x + ModularIndexing(x, 1, 4)`）
  - `test_projected_or_nonlinear_term_must_not_be_low[sum_with_floordiv]`（`x + FloorDiv(x, 2)`）
- **当前出问题的点**：
  - 用例单轴调用 `_low_axis_ids([x + FloorDiv(x, 2)], [("s:0", x)])` 并断言返回 `()`。
  - 但 `_low_axis_ids`（`split_tiling.py:85-101`）的既定规则是 `selected = low - high or low`（`:100`）：当 `low - high` 为空时，回退返回 `low`。同测试集已通过的基线用例 `test_low_minus_high_rule`（`[x, 2*x] -> ('s:0',)`）已锁死该回退语义。
  - 即使修好 P0-1（用 `coefficient == 1 and term.is_Symbol`），表达式中的第一项 `x` 进 `low = {'s:0'}`，第二项 `x // 2` 进 `high = {'s:0'}`，`low - high` 为空并触发 `or low`，必然返回 `('s:0',)`，不可能返回 `()`。
- **这个输入在哪里有校验 / 语义约束**：
  - 在非 Ascend 950 平台上，`NPUScheduling._supports_planned_schedule`（`scheduling.py:375-377`）会先拒绝含残余循环投影（`coordinate.has_loop_projections`）的 `CoordinatePlan`；Ascend 950 SIMT 路径允许该表达式进入 `_low_axis_ids`。
  - 因此这类表达式**本身是可达的**，问题不在输入不可达，而在用例断言与 `_low_axis_ids` 自身回退语义冲突。
- **实际从什么位置正常调用，以及用例应如何修正**：
  - 正常调用点：`SplitTiling.select_axes`（`split_tiling.py:824`）与 `NPUTritonKernel._bind_execution_entries`（`triton.py:485-488`）。
  - 正确写法应改为双轴用例 `_low_axis_ids([x + FloorDiv(x, 2), y], [("s:0", x), ("s:1", y)])`，断言返回 `('s:1',)`，验证投影项将 `x` 标为 `high` 并让位于纯单位步长轴 `y`。

---

### 10. 类别 11（R5，2 条）：`analyze_access_strides` 未登记符号 `idx` 要求判 `UNKNOWN` / `affine=False`

- **涉及用例**：
  - `test_unregistered_indirect_symbol_must_not_be_treated_as_affine`（`analyze_access_strides(idx * 2 + x, (x,), {}, analyzer)`）
  - `test_unregistered_indirect_symbol_must_not_allow_affine_ordering`（`analyze_access_strides(idx + 2 * x + 4 * y, (x, y), {}, analyzer)`）
- **当前出问题的点**：
  - 用例构造普通非负整数符号 `idx`，**显式传入空的 `indirect_axes={}`**，要求 `analyze_access_strides`（`access_facts.py:113-131`）识别出 `idx` 是间接索引并给出 `kinds[x] is UNKNOWN`、`indirect_axes is not None`、`affine is False`。
  - 在 `analyze_access_strides` 中，`indirect = address.free_symbols.intersection(indirect_axes)` 为空；`expand_mul(address).as_coefficients_dict(*variables)` 将不在 `variables` 里的自由符号 `idx` 归入常数项 `coeffs[1]`，与动态 shape 符号（如 `s0 * 2 + x`）完全等价，因此返回 `CONTIGUOUS` 和 `affine=True`。如果按用例字面强改，会把所有动态 shape 偏移符号误判为间接索引，破坏正常动态 shape 仿射分析。
- **这个输入在哪里有校验 / 登记**：
  1. `NPUAxisAnalyzer._collect_semantics`（`axis_analysis.py:731-748`）遍历 FX 图中每个 `LoopBody.bind_set_indirect_shim`，记录 `_IndirectFact`（含全部上游 `source_index_names`）。
  2. `NPUAxisAnalyzer._finish_plan`（`axis_analysis.py:978-989`）将其写入 `NodeCoordinateMap.indirect_bindings`。
  3. `NPUScheduling._install_coordinate_plan`（`scheduling.py:415-437`）保留原 `node._body.indirect_vars` 或通过 `reindex_loop_body`（`loop_body.py:210-226`）按捕获顺序填充新的 `node._body.indirect_vars`。
  4. `_collect_access_strides`（`split_tiling.py:112-116`）对每个存在 `node._body.indirect_vars` 的节点调用 `bind_indirect_axes(by_name[node.get_name()], variables, node._body.indirect_vars)`（内部 `zip(..., strict=True)`），把全部间接符号及其依赖轴完整登记进 `indirect[node.get_name()]`。
- **实际从什么位置正常调用，为什么不会有这种输入**：
  - 生产代码全仓仅有 **1 处**调用：`SplitTiling.execution_for_schedule` → `select_axes` → `_select_reduction_layout` → `_collect_access_strides`（`split_tiling.py:118-130`）。
  - 正常链路中，凡是索引表达式里出现的间接符号，必然已登记在 `node._body.indirect_vars` 并经 `bind_indirect_axes` 传入 `indirect_axes`，绝不会以未登记的普通 `Symbol("idx")` 配合 `indirect_axes={}` 传入 `analyze_access_strides`。用例应删除或改测上游 `indirect_vars` 登记链路。
