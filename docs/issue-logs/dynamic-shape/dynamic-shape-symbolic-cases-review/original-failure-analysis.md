---
title: 动态 shape 符号用例原始失败分析记录（重构版 37 条 + 旧版 15 条）
---

# 动态 shape 符号用例原始失败分析记录

本页保留两份去敏后的原始失败记录，供对照 [审查报告与优先级结论](index.md) 使用：
- 第一部分：重构版动态 shape 符号用例（`test_r1`～`test_r7`）37 条失败原始分析。
- 第二部分：重构前旧版用例（`test_ds_*`）15 条失败日志摘要（对应旧 `ir.py` 接口，已在最新 `master` 移除）。

---

## 一、重构版用例（`test_r1`～`test_r7`）37 条失败原始分析

- 来源日志：`<repo>/testcase/inductorfeaturecases/需求测试设计/动态shape/new_case_重构/log.txt`（实测环境 Python 3.11.13 / pytest 9.1.1）
- 被测源码基线：`torch_npu/_inductor`（重构后 `axis_analysis.py` / `split_tiling.py` / `access_facts.py` / `cpp_wrapper_npu.py`）
- 失败统计：共 **37 条 FAILED**（R3 20 条、R4 2 条、R5 3 条、R6 12 条；R1 / R2 / R7 无失败记录）。R3 的 13 条基线用例全部 PASSED。

| 用例文件 | 失败数 | 失败分布 |
| --- | ---: | --- |
| `test_r1_extremum_nodes.py` | 0 | — |
| `test_r2_symbol_arith_nodes.py` | 0 | — |
| `test_r3_axis_classification.py` | 20 | 投影/非线性 low 轴 ×9、`build_execution` 非法 block ×8、`build_roots` 超限 ×2、负 spatial extent ×1 |
| `test_r4_invalid_value_guards.py` | 2 | 零除数 / 零模数异常契约 ×2 |
| `test_r5_access_stride_nodes.py` | 3 | 未登记间接符号 ×2、`bind_indirect_axes` 丢依赖 ×1 |
| `test_r6_grouped_autotune_nodes.py` | 12 | 代表值分支 ×1、非正 `grid_target` ×3、非正 `block_sub` ×3、非法 bucket ×4、`group_id_count=None` ×1 |
| `test_r7_e2e_dynamic_shape.py` | 0 | — |
| **合计** | **37** | |

### 逐类原始测试步骤与实际输出

1. **类别 1（R3，9 条）**：`test_projected_or_nonlinear_term_must_not_be_low`
   - 参数：`floordiv2`、`floordiv4`、`modular`、`modular_div2`、`max`、`min`、`pow`、`sum_with_modular`、`sum_with_floordiv`。
   - 步骤：用 `x = nonneg_sym("x")` 构造 9 个表达式，调用 `_low_axis_ids([expr], [("s:0", x)])`。
   - 原始预期：`()`；实际输出：全部返回 `('s:0',)`（根因：`split_tiling.py` 的 `_low_axis_ids` 仅以 `coefficient == 1 and len(symbols) == 1` 判断 low，误把 `FloorDiv(x, 2)`、`ModularIndexing(...)`、`Max`/`Min`、幂项等只含一个自由符号的复杂项当成纯轴符号）。
2. **类别 2（R6，1 条）**：`test_cpp_wrapper_must_not_drop_representative_runtime_block_branch`
   - 步骤：构造 `runtime_block_rules` 含 `("representative_numel", 4096)`、`("max_grid", 4)` 的 plan，调用 `_generate_grouped_selection`。
   - 原始预期：生成代码体现代表值分支（含 `4096`）或显式拒绝；实际输出：只生成三参 lambda 与三参调用，不含 `4096`。
3. **类别 3（R4，2 条）**：`test_zero_divisor_failure_is_catchable_by_planning_contract`、`test_zero_modulus_failure_is_catchable_by_planning_contract`
   - 步骤：分别用 `FloorDiv(x, Integer(0), evaluate=False)` 和 `ModularIndexing(x, 1, Integer(0))` 调用 `NPUAxisAnalyzer.analyze_expression(expr, {x: 8})`。
   - 原始预期：抛出 `ValueError` / `CannotPlan*`；实际输出：抛出直接继承 `Exception` 的 `_CannotAnalyze('zero divisor or modulus in a reachable index')`。
4. **类别 4（R5，1 条）**：`test_bind_indirect_axes_must_not_silently_drop_unmatched_coordinate`
   - 步骤：`new_iter_vars=(x, y)`、`source_index_names=("y",)`，调用 `bind_indirect_axes(mapping, (x,), (installed,))`。
   - 原始预期：抛 `ValueError` 或保留 `{installed: frozenset({y})}`；实际输出：`{installed: frozenset()}`（根因：`access_facts.py:63` `zip` 缺 `strict=True`）。
5. **类别 5（R6，1 条）**：`test_cpp_wrapper_must_not_crash_on_absent_group_id_count`
   - 步骤：构造 `group_id_count=None` 的 plan，调用 `_generate_grouped_group_id`。
   - 原始预期：正常生成代码或抛 `ValueError`/`RuntimeError`；实际输出：`cpp_wrapper_npu.py:250` 抛 `TypeError`。
6. **类别 6（R3，8 条）**：`test_build_execution_rejects_invalid_vector_block`（`0 / -4 / 2.5 / "oops"`）、`test_build_execution_rejects_invalid_program_block`（`0 / -2 / 1.5 / "oops"`）
   - 原始预期：抛规划异常；实际输出：8 组全部静默返回（`split_tiling.py:1006-1010`）。
7. **类别 7（R6，6 条）**：`test_cpp_wrapper_must_reject_non_positive_grid_target`（`0 / -1 / -8`）、`test_cpp_wrapper_must_reject_non_positive_block_sub`（`0 / -1 / -32`）
   - 原始预期：抛 `ValueError`/`RuntimeError`；实际输出：6 组均正常返回含除零/负除数的 C++ 代码（`cpp_wrapper_npu.py:283-286,337-338`）。
8. **类别 8（R3，2 条）**：`test_build_roots_rejects_spatial_axes_beyond_root_limits`（7 个 spatial 轴）、`test_build_roots_rejects_reduction_axes_beyond_root_limits`（3 个 reduction 轴）
   - 原始预期：抛 `ValueError`/`CannotPlanRoots`；实际输出：不抛异常，spatial 因负切片回绕只返回 1 个 root，reduction 只返回 2 个 root（`split_tiling.py:956-959,972`）。
9. **类别 9（R3，1 条）**：`test_build_roots_rejects_negative_spatial_extent`
   - 步骤：`build_roots(make_plan(spatial=(-4,), reduction=(4,)))`。
   - 原始预期：抛 `ValueError`/`CannotPlanRoots`；实际输出：静默返回（`split_tiling.py:974-992`）。
10. **类别 10（R6，4 条）**：`test_cpp_wrapper_must_reject_invalid_bucket_boundaries`（`(64,32)`、`(32,32)`、`(-4,32)`、`(0,-8)`）
    - 原始预期：抛 `ValueError`/`RuntimeError`；实际输出：4 组均正常生成 `if/else if` 链。
11. **类别 11（R5，2 条）**：`test_unregistered_indirect_symbol_must_not_be_treated_as_affine`、`test_unregistered_indirect_symbol_must_not_allow_affine_ordering`
    - 步骤：`_strides(idx * 2 + x, (x,), {})` 与 `_strides(idx + 2 * x + 4 * y, (x, y), {})`。
    - 原始预期：`kinds[x] is UNKNOWN`、`indirect_axes is not None`、`affine is False`；实际输出：`CONTIGUOUS` / `affine=True` / `indirect_axes=None`（用例合理性见[主审查报告](index.md)第 2 节）。

---

## 二、旧版用例（`test_ds_*`）15 条失败基线（重构前 `ir.py`）

重构前旧版日志（`<workspace>/data/动态shape-cases/log.txt`）记录了 15 条失败，其中 13 条针对旧 `torch_npu/_inductor/codegen/ir.py` 的 `calculate_max_remainder` / `analyze_floordiv_expression` / `analyze_modular_expression` / `split_expression`（**最新 `master` `c716a65` 已整体重构移除这些函数**），另 2 条为 `cpp_wrapper_npu.py` grouped runtime block（延续为重构版的类别 2 与类别 7）：

| 旧版失败用例 | 失败原因 | 在最新 `master` 的状态 |
| --- | --- | --- |
| `test_tc_i01_integer_divisor_symbolic_length_raises` | `calculate_max_remainder` 对 `u0 - 1 >= 3` 求 bool 抛 `TypeError` | 旧接口已随重构移除 |
| `test_tc_i02_integer_modulus_symbolic_length_raises` | `ModularIndexing` 路径同上 | 旧接口已随重构移除 |
| `test_tc_c04_sympy_integer_coeff_should_not_raise` | `sympy.Integer` 系数触发同上 `TypeError` | 旧接口已随重构移除 |
| `test_tc_c12_analyze_should_not_raise_typeerror` | `analyze_floordiv_expression` 未捕获上述 `TypeError` | 旧接口已随重构移除 |
| `test_tc_c06_symbol_divisor_lower_zero_should_not_split` | divisor 下界为 0 仍判可拆 | 旧接口已随重构移除 |
| `test_tc_c07_symbol_mod_lower_zero_should_not_split` | mod 下界为 0 仍判可拆 | 旧接口已随重构移除 |
| `test_tc_g01_zero_lower_divisor_should_not_split` | `lower_value >= max_remainder_sum` 未严格证明 `<` | 旧接口已随重构移除 |
| `test_tc_c09_substring_false_positive_floordiv` | 字符串包含 `"s1" in "s10"` 误判可拆 | 旧接口已随重构移除 |
| `test_tc_c10_substring_false_positive_modular` | modular 路径同上 | 旧接口已随重构移除 |
| `test_tc_g03_substring_name_should_not_prove_inequality` | 同上子串误判存在数值反例 | 旧接口已随重构移除 |
| `test_tc_g02_symbol_subset_must_not_claim_zero_remainder` | 仅凭符号集合包含就断言余数 0 | 旧接口已随重构移除 |
| `test_tc_c11_exception_should_not_be_swallowed` | `ValueRangeError` 被静默吞成 `False` | 旧接口已随重构移除 |
| `test_tc_e05_symbolic_lower_should_not_raise_typeerror` | `split_expression` 误写 `lower["free_symbols"]` | 旧接口已随重构移除 |
| `test_tc_e06_runtime_block_call_drops_representative_and_max_grid` | C++ 调用丢失 `representative_numel`/`max_grid` | **仍存在（对应重构版类别 2）** |
| `test_tc_e06_runtime_block_lambda_lacks_positivity_guard` | C++ lambda 缺少 `expected_grid`/`block_sub` 正性保护 | **仍存在（对应重构版类别 7）** |
