---
title: 动态 shape 符号用例（重构版）37 条失败审查、自然可达性与修复优先级
---

# 动态 shape 符号用例（重构版）37 条失败审查、上游 GPU 对照与分级结论

本文归档 NPU Inductor 动态 shape 符号重构版（`test_r1`～`test_r7`）中 11 类共 37 条失败用例的实测复现、**用例合理性审查（逻辑自洽 + 上游 PyTorch GPU 对照 + 正常入口自然可达性）**、类别分级、P0 修复评估，以及**全部 37 条用例的逐条分析总表**。

## 1. 核心结论

1. **最新 `torch_npu 2.13` 日构建仍在 37 条失败复现集中 100% 复现**：在 `NPU_A5` 的 `pta_213_case` 环境安装 `torch-learn` 下载的 `torch_npu 2.13.0.dev20261228`（`v2.13.0` 分支 build `20261228.2`，内部 `git_version=2d5543030497`）后，清理 `/tmp/torchinductor*` 并使用新缓存目录按 11 类 37 条步骤实测，**37 failed / 0 passed**，失败分类和报错与旧基线一致。
2. **按“不手动绕过校验，能否从正常入口自然触发”判断，实际问题只有 2 个 P0，共涉及 8 条用例**：
   - **P0-1：`_low_axis_ids` 轴分类错误（7 条）**：把 `FloorDiv`、`ModularIndexing`、`Max`/`Min`、幂运算等只含一个自由符号的复杂项误判为纯单位步长 `low` 轴。
   - **P0-2：C++ wrapper 动态 Block 计算缺少代表值分支（1 条）**：生成的 C++ lambda 和调用只接收 `axis_numel`、`expected_grid`、`block_sub`，丢弃 `representative_numel`、`max_grid`，与 Python `resolve_grouped_runtime_block` 产生分歧。
   - **P1：当前没有自然可达的独立实际问题。**
   - **P2（防御性加固，25 条）**：类别 3（2）、类别 4（1）、类别 5（1）、类别 6（8）、类别 7（6）、类别 8（2）、类别 9（1）、类别 10（4）。这些用例需要直接构造零除数/零模数、手工拼接不等长内部数据、传入调用点不会传入的畸形 override，或篡改内部 dict/Plan。原先暂列 P1 的类别 3、4 也已按统一标准降为 P2。
   - **Invalid（用例前提或断言本身不合理，4 条）**：类别 11（2 条）与类别 1 的 `sum_with_modular` / `sum_with_floordiv`（2 条）。**应先修改或删除用例，不能按字面改源码。**
3. **两个 P0 均尚未修复**：最新包内 `_low_axis_ids` 仍按 `coefficient == 1 and len(symbols) == 1` 判 low，C++ wrapper 仍只生成三参调用。

---

## 2. 评判标准与重点争议剖析

判断每条失败用例是否合理，综合三把尺子：
1. **逻辑自洽性**：期望结果是否与数学定义、函数 docstring/注释及同套基线用例一致。
2. **上游 PyTorch（GPU Inductor）对照**：同样语义在上游 `torch._inductor`（`simd.py`、`sizevars.py`、`symbol.py`）及 RTX 4090 GPU 上如何界定契约。
3. **正常入口自然可达性**：合法用户程序经正常 `torch.compile` 入口运行时，无需直接调用内部函数、传入不可能由上游生成的值、用 `object.__new__` / `evaluate=False` 绕过构造校验或篡改中间结构，能否走到该分支。

“很少见但正常可达”仍属于实际问题，可以因影响小降低优先级；“需要人工绕过或篡改才能到达”属于防御性用例。两种情况的判断依据是触发路径，不能都用触发概率代替。

### 2.1 为什么“用例前提/断言不合理”的 4 条不能按字面改源码

#### （1）类别 11（2 条）：`idx * 2 + x` 与 `idx + 2 * x + 4 * y`

- **用例做法**：构造普通符号 `idx = sympy.Symbol("idx", integer=True, nonnegative=True)`，**显式传 `indirect_axes={}`**，调 `analyze_access_strides(idx * 2 + x, (x,), {}, analyzer)`，要求 `kinds[x] == UNKNOWN` 且 `indirect_axes is not None`；第二条传 `idx + 2 * x + 4 * y` 要求 `affine == False`。
- **为什么不合理**：
  1. **与真实动态 shape 符号 100% 不可区分**：对比真实动态切片地址 `s0 * 2 + x`、`s0 + 2 * x + 4 * y`（`s0` 是动态维度/偏移符号，`indirect_axes={}`）。在 sympy 层，`idx` 与 `s0` 都是普通正整数 `Symbol`，除变量名字符串外没有任何类型或属性差异，底层纯函数不可能靠猜变量名识别谁是间接索引。
  2. **按用例字面改代码会反伤所有动态 shape**：真实动态 shape 索引里 `2 * s0 + x` 中 `2 * s0` 只是循环外常量偏移，`x` 仍是单位步长（`CONTIGUOUS`）、地址仍是仿射的（`affine=True`）。如果把所有不在 `variables` 里的未登记自由符号都判 `UNKNOWN` 和 `affine=False`，动态 shape 仿射分析会大面积退化。
  3. **上游 GPU 同样不认可该预期**：上游 `SIMDKernel.is_indirect_indexing`（`simd.py:1055-1057`）只认 `SymT.TMP`（`tmp*`）；`is_broadcasted`（`simd.py:1068-1070`）明确把非 `range_tree_nodes` 的普通自由符号当成非迭代符号（如 stride）跳过。
- **正确改法**：不要抹空 `indirect_axes` 逼底层函数“猜”，改为测上游登记链路（`_collect_access_strides` / `extract_access_facts` 是否漏登记 `node._body.indirect_vars`）；若坚持在 `analyze_access_strides` 兜底，也只针对显式 `SymT.TMP`/`SymT.INDIRECT` 符号。

#### （2）类别 1 中的 2 条：`sum_with_modular`（`x + ModularIndexing(x, 1, 4)`）与 `sum_with_floordiv`（`x + x // 2`）

- **用例做法**：单轴调用 `_low_axis_ids([x + FloorDiv(x, 2)], [("s:0", x)])`，断言返回 `()`。
- **为什么与同一测试集自相矛盾**：
  1. `_low_axis_ids`（`split_tiling.py:81-101`）文档化规则为：`selected = low - high or low`（当所有 `low` 轴都被标 `high` 导致 `low - high` 为空时，回退返回全部 `low` 轴）。同文件已 PASS 的基线用例 `test_low_minus_high_rule`（`[x, 2*x]`）已经锁死了这一回退语义。
  2. 即使**完全修好了类别 1 的 bug**，把 `x + x // 2` 代入走一遍：
     - 项 1 `x`（纯轴、系数 1）→ `low = {'s:0'}`；
     - 项 2 `x // 2`（投影项，修复后归 `high`）→ `high = {'s:0'}`；
     - `low - high` = `set()` → 触发 **`or low`** 回退 → **必然返回 `('s:0',)`，绝不可能是 `()`**。
  3. 没有任何实现能同时让 `test_low_minus_high_rule`（`[x, 2*x] -> ('s:0',)`）和单轴 `x + x // 2 -> ()` 同时通过。
- **正确改法**：改为双轴用例 `_low_axis_ids([x + FloorDiv(x, 2), y], [("s:0", x), ("s:1", y)])`，修复前返回 `('s:0', 's:1')`，修复后 `low={'s:0','s:1'}, high={'s:0'}`，返回 `('s:1',)`，准确验证“投影项把 `x` 标成 high 并让位于纯单位步长轴 `y`”。

### 2.2 “绕过前面入口校验 / 篡改中间产物直调内部函数”的合理性评判

本次 37 条失败里，P2 的 **25 条**全部属于上游入口已有校验（或真实链路根本不可能产出该输入），但用例用 `object.__new__`、`evaluate=False` 或手工拼装畸形中间 dict/Plan，绕过入口直调下划线私有方法或内部静态入口：

- **明确绕过上游入口校验的实例**：
  - 类别 3（零除数）：`FloorDiv(x, 0)` 构造期自己就抛 `ZeroDivisionError`，用例用 `evaluate=False` 强行绕过；且 `NPUAxisAnalyzer.build_best_plan`（`axis_analysis.py:1486`）已有 `except _CannotAnalyze`。
  - 类别 8（超 `root_limits`）：`NPUAxisAnalyzer.build_best_plan`（`axis_analysis.py:1477-1482`）已有 `(6, 2)` 门禁，全仓库仅 `scheduling.py:402` 调用 `build_roots`，用例绕过门禁硬拼 7 轴 `CoordinatePlan`。
  - 类别 9（负 extent）：PyTorch 构图/FakeTensor 阶段已拦截负 shape，用例手工构造 `spatial=(-4,)`。
  - 类别 5 / 7 / 10（grouped plan 11 条）：`grouped_candidate_plan` 由 `symbolic_grouping.py` 与 `triton_heuristics.py` 内部生成（`group_id_count` 恒正、`grid_target`/`block_sub` 恒正、`buckets` 严格递增非负）；用例用 `object.__new__` 跳过构造、篡改中间 dict（如 `group_id_count=None`——连 Python 侧 `triton_heuristics.py:2523` 的 `range(group_id_count)` 都过不去）直调私有方法 `_generate_grouped_*`。
  - 类别 6（8 条）：全仓库仅 `split_tiling.py:949` 调 `cls.build_execution(roots, selection)`，根本不传 `vector_blocks`/`program_blocks`，用例手工传入 `"oops"` / `2.5` / `-4` / `0`。
  - 类别 4（1 条）：仅 `split_tiling.py:114` 一处调用，`mapping` 与 `variables` 来自同一 `CoordinatePlan` 长度恒等。
- **工程评判结论**：
  - 校验应放在**信任边界**，内部私有方法不以承受任意手工篡改的畸形 dict 为目标。
  - 这类用例**作为“功能缺陷回归”是不合理的**，不能把它们与自然可达的线上 bug 混排成实际待修问题，也不应阻塞合入；仅对 docstring 承诺或 `strict=True` 等低成本防线按 **P2 内部不变量加固**处理。

### 2.3 上游 GPU 对照实测证据

在 RTX 4090（`torch 2.4.1+cu121`）与 `pta_213` 内置上游 `torch 2.13.0` 上核对：

- `FloorDiv(x, 0)`：直接抛 `ZeroDivisionError: division by zero`（无法自然构造出零除数节点）。
- `FloorDiv(x, 0, evaluate=False)` 与 `ModularIndexing(x, 1, 0)` 经 `SizeVarAllocator().simplify(...)`：原样返回 `(x//0)`、`ModularIndexing(x, 1, 0)`，不抛 `ValueError`。
- `sympy.expand_mul(expr).as_coefficients_dict(x)`：
  - `x + s0` → `{x: 1, 1: s0}`（`coeff_x = 1`）
  - `idx * 2 + x` → `{x: 1, 1: 2*idx}`（`coeff_x = 1`，与 `x + s0` 无法区分）
  - `x + FloorDiv(x, 2)` → `{x: 1, (x//2): 1}`（`coeff_x = 1`）
  - `FloorDiv(x, 2)` → `{(x//2): 1}`（`coeff_x = None`）
  - `ModularIndexing(x, 1, 4)` → `{ModularIndexing(x, 1, 4): 1}`（`coeff_x = None`）
- 上游 GPU `torch.compile(dynamic=True)` E2E：含投影索引的 `view + transpose + contiguous` PASS；空 tensor `(0, 16)` PASS。

---

## 3. 类别分级定义与按定级排序总表

### 3.1 级别定义

- **P0（自然可达的功能/语义缺陷）**：正常入口无需绕过校验即可触发，并造成切分轴错误、Python/C++ 行为分歧或功能错误。即使触发场景较少，只要自然可达仍按实际缺陷处理。
- **P1（自然可达但影响较小的实际问题）**：正常入口可触发，但影响范围或后果较小。本轮没有自然可达的独立问题，因此当前为 **0 项**。
- **P2（内部防御性加固）**：正常入口不会产生该输入，必须直接调用内部函数、人工构造畸形值或篡改中间状态才能到达；仅用于补齐 docstring/防御性校验，不计入实际待修问题。
- **Invalid（用例不合理）**：用例前提与动态 shape / 上游 GPU 语义冲突，或与同套基线用例自相矛盾，需先修改/删除用例。

### 3.2 按定级排序的类别总表（P0 → P2 → Invalid，同级按影响条数倒排）

| 序号 | 定级 | 类别 | 条数 | 真实链路可达性 | 绕过入口校验？ | 问题概述 | 处理策略 |
| ---: | --- | --- | ---: | --- | --- | --- | --- |
| 1 | **P0** | 类别 1（R3，有效部分） | **7** | **自然可达**（`FloorDiv`/`ModularIndexing`/`Max`/`Min` 等） | 否（真实进入 `_low_axis_ids`） | `_low_axis_ids` 误判投影/极值/幂项为 low 轴 | **P0 必修**：遍历全部项，仅当 `coefficient == 1 and term.is_Symbol` 时判 low |
| 2 | **P0** | 类别 2（R6） | **1** | **必现**（`triton_heuristics.py:3963` 真实写入） | 否（真实 plan 字段） | C++ wrapper 静默丢弃 `representative_numel`/`max_grid` | **P0 必修**：C++ lambda 补齐代表值分支或显式拒绝 |
| 3 | **P2** | 类别 6（R3） | **8** | 不可达（调用点不传 override） | 是（手工传 `"oops"`/`2.5`） | `build_execution` 未校验 `vector_blocks`/`program_blocks` | P2 补入口正整数/正符号校验；用例降权 |
| 4 | **P2** | 类别 7（R6） | **6** | 不可达（plan 生成器恒产正值） | 是（`object.__new__` + 篡改 dict） | C++ wrapper 未校验 `grid_target`/`block_sub` > 0 | P2 补 codegen 正性断言与 Python 对齐 |
| 5 | **P2** | 类别 10（R6） | **4** | 不可达（`symbolic_grouping` 产递增非负） | 是（篡改 dict 直调私有方法） | 非法 bucket 边界未拒绝且测错层级 | P2 前置到 `symbolic_grouping` 校验（含防 `bool`），补测正确层级 |
| 6 | **P2** | 类别 3（R4） | **2** | 零除数不可达；零模数也需人工构造 | 是（`evaluate=False` + 跳过 `build_best_plan`） | `_CannotAnalyze` 未在 `rewrite_address`/`_bind_address` 转 `CannotPlanAccess` | P2 可按 docstring 契约补调用边界转换，用例改测边界而非私有异常 |
| 7 | **P2** | 类别 8（R3） | **2** | 不可达（`build_best_plan` 已有 `(6,2)` 门禁） | 是（绕过门禁硬拼 7 轴 plan） | `build_roots` 超限负切片静默截断 | P2 入口补长度检查 + `zip(strict=True)` |
| 8 | **P2** | 类别 4（R5） | **1** | 正常链路不可达（同源 `CoordinatePlan`） | 是（手工拼不等长坐标/root） | `bind_indirect_axes` 的 `roots = dict(zip(coordinates, variables))` 未严格配对 | P2 可补 `zip(..., strict=True)` |
| 9 | **P2** | 类别 5（R6） | **1** | 不可达（`group_id_count` 恒正，Python 侧也需正数） | 是（`object.__new__` + 篡改 `None`） | `_generate_grouped_group_id` 对 `None` 抛 `TypeError` | P2 兼容 `None` 与 `_resolve_group_id` 对齐 |
| 10 | **P2** | 类别 9（R3） | **1** | 不可达（FakeTensor 阶段已拦截负 shape） | 是（手工构造 `spatial=(-4,)`） | `build_roots` 未拒绝负 spatial extent | P2 仅拒绝 `extent < 0`，保留 `extent == 0` 合法 |
| 11 | **Invalid** | 类别 1（R3，`sum_with_*`） | **2** | 表达式可达，但断言与 `low - high or low` 冲突 | 否 | 单轴 `x + x//2` / `x + mod` 断言 `()` 与基线规则互斥 | **先改用例**：改为双轴 `[x + x//2, y] -> ('s:1',)` |
| 12 | **Invalid** | 类别 11（R5） | **2** | 不可达且反伤正常动态 shape | 是（人为置空 `indirect_axes={}`） | 未登记普通符号 `idx` 要求判 `UNKNOWN`/`affine=False` | **先改/删用例**：改测上游 `indirect_vars` 登记完整性 |

---

## 4. 全部 37 条失败用例逐条分析总表（按定级顺序：P0 → P2 → Invalid）

| # | 定级 | 所属类别 | 文件 | 原始用例名与参数 | 真实链路可达？ | 绕过入口校验？ | 上游 GPU 对照 | 用例合理性 | 结论与建议 |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **P0** | 类别 1 | `test_r3_axis_classification.py` | `test_projected_or_nonlinear_term_must_not_be_low[floordiv2]` (`x//2`) | 自然可达（view/reshape） | 否 | `FloorDiv(x,2)` 属于复杂项，不具备单位步长轴符号语义 | 合理 | 修 `_low_axis_ids` |
| 2 | **P0** | 类别 1 | `test_r3_axis_classification.py` | `test_projected_or_nonlinear_term_must_not_be_low[floordiv4]` (`x//4`) | 必现（view/reshape） | 否 | 同上 | 合理 | 修 `_low_axis_ids` |
| 3 | **P0** | 类别 1 | `test_r3_axis_classification.py` | `test_projected_or_nonlinear_term_must_not_be_low[modular]` (`ModularIndexing(x,1,4)`) | 必现（transpose/view） | 否 | 同上 | 合理 | 修 `_low_axis_ids` |
| 4 | **P0** | 类别 1 | `test_r3_axis_classification.py` | `test_projected_or_nonlinear_term_must_not_be_low[modular_div2]` (`ModularIndexing(x,2,8)`) | 必现（transpose/view） | 否 | 同上 | 合理 | 修 `_low_axis_ids` |
| 5 | **P0** | 类别 1 | `test_r3_axis_classification.py` | `test_projected_or_nonlinear_term_must_not_be_low[max]` (`Max(x,1)`) | 可达（pad/clamp 索引） | 否 | 非纯 `x` 项，不判单位步长 | 合理 | 修 `_low_axis_ids` |
| 6 | **P0** | 类别 1 | `test_r3_axis_classification.py` | `test_projected_or_nonlinear_term_must_not_be_low[min]` (`Min(x,1)`) | 可达（clamp/slice 索引） | 否 | 非纯 `x` 项，不判单位步长 | 合理 | 修 `_low_axis_ids` |
| 7 | **P0** | 类别 1 | `test_r3_axis_classification.py` | `test_projected_or_nonlinear_term_must_not_be_low[pow]` (`x**2`) | 极少见（非线性索引） | 否 | 非线性，不判单位步长 | 合理 | 随类别 1 一并修复 |
| 8 | **P0** | 类别 2 | `test_r6_grouped_autotune_nodes.py` | `test_cpp_wrapper_must_not_drop_representative_runtime_block_branch` | **必现**（grouped+cpp_wrapper） | 否（真实字段） | NPU 特性；遵循 Py/C++ 一致原则 | 合理 | **P0 必修**：补代表值分支或拒绝 |
| 9 | **P2** | 类别 3 | `test_r4_invalid_value_guards.py` | `test_zero_divisor_failure_is_catchable_by_planning_contract` | **不可达**（构造期先抛 `ZeroDivisionError`） | 是（`evaluate=False`+跳入口） | 上游 `simplify` 原样保留，不抛 `ValueError` | 内部防御用例 | P2 可补调用边界异常转换，不按自然功能缺陷计数 |
| 10 | **P2** | 类别 3 | `test_r4_invalid_value_guards.py` | `test_zero_modulus_failure_is_catchable_by_planning_contract` | 正常链路不可达 | 是（跳过 `build_best_plan`） | 上游 `simplify` 原样保留，不抛 `ValueError` | 内部防御用例 | 同上，若补则转换为 `CannotPlanAccess` |
| 11 | **P2** | 类别 4 | `test_r5_access_stride_nodes.py` | `test_bind_indirect_axes_must_not_silently_drop_unmatched_coordinate` | 正常链路不可达 | 是（手工不等长输入） | NPU 内部函数；应防 `zip` 静默截断 | 内部防御用例 | P2 可补 `zip(..., strict=True)` |
| 12 | **P2** | 类别 6 | `test_r3_axis_classification.py` | `test_build_execution_rejects_invalid_vector_block[zero]` (`0`) | 不可达（主链路不传 override） | 是（直调静态入口传畸形值） | 上游不会传 0 block | 过度防御 | P2 补正整数/正符号校验 |
| 13 | **P2** | 类别 6 | `test_r3_axis_classification.py` | `test_build_execution_rejects_invalid_vector_block[negative]` (`-4`) | 不可达 | 是 | 同上 | 过度防御 | 同上 |
| 14 | **P2** | 类别 6 | `test_r3_axis_classification.py` | `test_build_execution_rejects_invalid_vector_block[float]` (`2.5`) | 不可达 | 是 | 同上 | 过度防御 | 同上 |
| 15 | **P2** | 类别 6 | `test_r3_axis_classification.py` | `test_build_execution_rejects_invalid_vector_block[string]` (`"oops"`) | 不可达 | 是 | 同上 | 过度防御 | 同上 |
| 16 | **P2** | 类别 6 | `test_r3_axis_classification.py` | `test_build_execution_rejects_invalid_program_block[zero]` (`0`) | 不可达 | 是 | 同上 | 过度防御 | 同上 |
| 17 | **P2** | 类别 6 | `test_r3_axis_classification.py` | `test_build_execution_rejects_invalid_program_block[negative]` (`-2`) | 不可达 | 是 | 同上 | 过度防御 | 同上 |
| 18 | **P2** | 类别 6 | `test_r3_axis_classification.py` | `test_build_execution_rejects_invalid_program_block[float]` (`1.5`) | 不可达 | 是 | 同上 | 过度防御 | 同上 |
| 19 | **P2** | 类别 6 | `test_r3_axis_classification.py` | `test_build_execution_rejects_invalid_program_block[string]` (`"oops"`) | 不可达 | 是 | 同上 | 过度防御 | 同上 |
| 20 | **P2** | 类别 7 | `test_r6_grouped_autotune_nodes.py` | `test_cpp_wrapper_must_reject_non_positive_grid_target[0]` | 不可达（生成器恒产正值） | 是（`object.__new__`+篡改 dict） | NPU 特性；Python 侧已拒 | 过度防御 | P2 在 C++ codegen 校验 `> 0` |
| 21 | **P2** | 类别 7 | `test_r6_grouped_autotune_nodes.py` | `test_cpp_wrapper_must_reject_non_positive_grid_target[-1]` | 不可达 | 是 | 同上 | 过度防御 | 同上 |
| 22 | **P2** | 类别 7 | `test_r6_grouped_autotune_nodes.py` | `test_cpp_wrapper_must_reject_non_positive_grid_target[-8]` | 不可达 | 是 | 同上 | 过度防御 | 同上 |
| 23 | **P2** | 类别 7 | `test_r6_grouped_autotune_nodes.py` | `test_cpp_wrapper_must_reject_non_positive_block_sub[0]` | 不可达 | 是 | 同上 | 过度防御 | 同上 |
| 24 | **P2** | 类别 7 | `test_r6_grouped_autotune_nodes.py` | `test_cpp_wrapper_must_reject_non_positive_block_sub[-1]` | 不可达 | 是 | 同上 | 过度防御 | 同上 |
| 25 | **P2** | 类别 7 | `test_r6_grouped_autotune_nodes.py` | `test_cpp_wrapper_must_reject_non_positive_block_sub[-32]` | 不可达 | 是 | 同上 | 过度防御 | 同上 |
| 26 | **P2** | 类别 10 | `test_r6_grouped_autotune_nodes.py` | `test_cpp_wrapper_must_reject_invalid_bucket_boundaries[(64, 32)]` | 不可达（生成器递增非负） | 是（篡改 dict+测错层） | NPU 特性 | 过度防御/测错层 | P2 前置到 `symbolic_grouping` 校验 |
| 27 | **P2** | 类别 10 | `test_r6_grouped_autotune_nodes.py` | `test_cpp_wrapper_must_reject_invalid_bucket_boundaries[(32, 32)]` | 不可达 | 是 | 同上 | 过度防御/测错层 | 同上 |
| 28 | **P2** | 类别 10 | `test_r6_grouped_autotune_nodes.py` | `test_cpp_wrapper_must_reject_invalid_bucket_boundaries[(-4, 32)]` | 不可达 | 是 | 同上 | 过度防御/测错层 | 同上 |
| 29 | **P2** | 类别 10 | `test_r6_grouped_autotune_nodes.py` | `test_cpp_wrapper_must_reject_invalid_bucket_boundaries[(0, -8)]` | 不可达 | 是 | 同上 | 过度防御/测错层 | 同上 |
| 30 | **P2** | 类别 8 | `test_r3_axis_classification.py` | `test_build_roots_rejects_spatial_axes_beyond_root_limits` (7 spatial) | 不可达（`build_best_plan` 已拦截） | 是（绕过上游门禁） | 上游不靠负切片截断前缀 | 独立入口防御 | P2 补长度校验 + `strict=True` |
| 31 | **P2** | 类别 8 | `test_r3_axis_classification.py` | `test_build_roots_rejects_reduction_axes_beyond_root_limits` (3 reduction) | 不可达（`build_best_plan` 已拦截） | 是（绕过上游门禁） | 同上 | 独立入口防御 | 同上 |
| 32 | **P2** | 类别 5 | `test_r6_grouped_autotune_nodes.py` | `test_cpp_wrapper_must_not_crash_on_absent_group_id_count` | 不可达（Python 侧初始化也需正整数） | 是（`object.__new__`+改 `None`） | NPU 特性 | 伪场景/过度防御 | P2 兼容 `None`，不阻塞合入 |
| 33 | **P2** | 类别 9 | `test_r3_axis_classification.py` | `test_build_roots_rejects_negative_spatial_extent` (`spatial=(-4,)`) | 不可达（FakeTensor 拦截负 shape） | 是（手工拼负 extent） | 上游 GPU 仅 `0` 合法（实测 PASS） | 过度防御 | P2 拒 `< 0`，保留 `== 0` |
| 34 | **Invalid** | 类别 1 | `test_r3_axis_classification.py` | `test_projected_or_nonlinear_term_must_not_be_low[sum_with_modular]` (`x + ModularIndexing(x,1,4)`) | 表达式可达，但断言错 | 否 | 差分步长允许非空；与 `low-high or low` 冲突 | **不合理** | 改双轴 `[x+mod, y] -> ('s:1',)` |
| 35 | **Invalid** | 类别 1 | `test_r3_axis_classification.py` | `test_projected_or_nonlinear_term_must_not_be_low[sum_with_floordiv]` (`x + x//2`) | 表达式可达，但断言错 | 否 | 同上，与 `test_low_minus_high_rule` 互斥 | **不合理** | 改双轴 `[x+x//2, y] -> ('s:1',)` |
| 36 | **Invalid** | 类别 11 | `test_r5_access_stride_nodes.py` | `test_unregistered_indirect_symbol_must_not_be_treated_as_affine` (`idx*2+x`) | 不可达且反伤 `s0*2+x` | 是（置空 `indirect_axes={}`） | 上游 GPU 仅认 `SymT.TMP`，不判 `UNKNOWN` | **不合理** | **删或改测上游 `indirect_vars` 登记** |
| 37 | **Invalid** | 类别 11 | `test_r5_access_stride_nodes.py` | `test_unregistered_indirect_symbol_must_not_allow_affine_ordering` (`idx+2*x+4*y`) | 不可达且反伤 `s0+2*x+4*y` | 是（置空 `indirect_axes={}`） | 同上，上游 GPU 保持 `affine=True` | **不合理** | **删或改测上游 `indirect_vars` 登记** |

---

## 5. 两个 P0 的修复评估

### 5.1 P0-1：`_low_axis_ids` 的 low 轴判定

`_low_axis_ids` 内部的两个集合含义如下：

- **low**：某个轴在索引表达式中以系数为 `1` 的纯轴符号出现，例如 `x`。
- **high**：某个轴出现在非纯单位步长项中，例如 `2*x`、`x // 2`、`ModularIndexing(...)`、`Max(x, 1)`、`x**2`。
- 最终规则是 `selected = low - high or low`。同一轴既以 `x` 出现、又以投影或非线性项出现时，`low - high` 会移除它；当所有 low 轴都被移除时，回退返回原 low 集合。

当前实现先调用无约束的 `as_coefficients_dict()`，再把满足 `coefficient == 1 and len(symbols) == 1` 的项加入 low。`FloorDiv(x, 2)` 等复杂项本身恰好被拆成一个系数为 `1`、仅含一个自由符号的 term，于是被误判成 `x` 这样的纯轴符号。

最小修复是在保留全部 term 的前提下判断该项本身是否为轴符号：

```python
if coefficient == 1 and term.is_Symbol:
    low.add(axis)
else:
    high.add(axis)
```

仅把调用改成 `as_coefficients_dict(*axis_symbols)` 会丢掉复杂 term。单轴 `FloorDiv(x, 2)` 看似能因此返回 `()`，但双轴 `[x + x // 2, y]` 无法把 `x` 记入 high，仍会错误选中 `x`。`term.is_Symbol` 同时保住“7 个单轴有效用例返回 `()`”和 `low - high or low` 的回退契约。

基于最新 wheel 做白盒验证的结果：

- 7 个有效表达式在应用上述判定后均返回 `()`。
- 基线 `[x, 2*x]` 仍返回 `('s:0',)`。
- 双轴 `[x + x // 2, y]` 返回 `('s:1',)`，投影项正确把 `x` 标为 high。
- 两个 Invalid 单轴 `x + x // 2` / `x + ModularIndexing(...)` 仍返回 `('s:0',)`，符合回退规则。

这项修复改动集中、复杂度低，核心判断只有一行。

### 5.2 P0-2：C++ wrapper 补齐动态 Block 分支

Python 侧 `resolve_grouped_runtime_block` 接收 `axis_numel`、`expected_grid`、`block_sub`，并可选接收 `representative_numel`、`max_grid`。真实 grouped plan 构造会给规则写入这两个字段；C++ wrapper 当前生成的 lambda 和调用只保留前三项，导致同一 plan 在 Python 与 C++ 两条路径得到不同 Block。

推荐修复是镜像 Python 的判定分支，把决定结果所需的 `representative_numel`、`max_grid` 一并传入生成的 C++ lambda，并补上对应的调用参数。若 C++ 路径暂时无法表达该分支，至少应在代码生成阶段显式拒绝，避免静默生成与 Python 不一致的代码。

改动集中在 `_generate_grouped_selection` 的 lambda 签名/函数体与调用代码生成，并需要和 Python `resolve_grouped_runtime_block` 做逐分支一致性验证，属于范围局部的**中低复杂度**修复。最新 wheel 中该生成逻辑仍为三参调用，两个 P0 都尚未修复。

## 6. 最新实测复现与材料范围

- **设备与环境**：`NPU_A5`，`pta_213_case`，Python 3.11.15，`torch 2.13.0+cpu`、`triton 3.6.0`、`triton-ascend 3.6.0+dev20261219`。
- **安装包**：通过 `torch-learn/scripts/tools/download_torch_npu_daily.py` 下载 `v2.13.0` 分支 build `20261228.2`，安装 `torch_npu 2.13.0.dev20261228`；wheel 为 `torch_npu-2.13.0.dev20261228-cp311-cp311-manylinux_2_28_x86_64.whl`，SHA-256 为 `5d88be1bbd9de5a1e030203c44b276e7660a14425c73b197b3a99e6f4176e85f`。包内 `git_version` 为 `2d5543030497003e4d5d44513958d538145cdf62`，安装后的 2765 个包文件与 wheel 逐字节一致。
- **缓存处理**：清理前存在 `/tmp/torchinductor_root`；执行 `rm -rf /tmp/torchinductor*` 并确认相关目录为空后，使用全新的 `/tmp/torchinductor_dynamic_shape_recheck_v213_20261228` 运行测试。
- **复现命令**：

  ```bash
  conda activate pta_213_case
  rm -rf /tmp/torchinductor*
  export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_dynamic_shape_recheck_v213_20261228
  pytest -v --tb=line scripts/repro/dynamic_shape_symbolic_cases_review/test_repro_dynamic_shape_37.py
  ```

- **实测结果**：**37 failed, 0 passed, 14 warnings in 5.98s**。失败分布与旧基线一致，两个 P0、25 条 P2 防御项和 4 条 Invalid 用例均已覆盖。

本次归档的完整测试内容，是 [test_repro_dynamic_shape_37.py](../../../../scripts/repro/dynamic_shape_symbolic_cases_review/test_repro_dynamic_shape_37.py) 中的 **37 条失败复现集**。它忠实保留原始 37 条失败断言，属于内部函数与代码生成结果的单元级复现。原日志中的 `test_r1_*`～`test_r7_*` 原始测试文件及其余通过用例未在本机、仓库或 `NPU_A5` 工作区找到，因此本报告覆盖的是已归档的 37 条失败复现集。

同目录补充材料：

- [剩余 29 条非 P0 用例逐项排查：问题点、校验位置与正常调用链](non-p0-case-callchain-analysis.md)
- [原始失败分析与旧版 15 条基线记录](original-failure-analysis.md)
- 复现脚本与说明：`scripts/repro/dynamic_shape_symbolic_cases_review/`（含 `test_repro_dynamic_shape_37.py` 与 `README.md`）
