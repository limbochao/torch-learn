# -*- coding: utf-8 -*-
"""DS-G 除数/余数判定的拆分探测（对应 TC-G-01 ~ TC-G-03）。

C-06/C-07 已记录：divisor(mod) 下界为 0 时仍判可拆 —— ir.py:829-830 的判定是
`lower_value >= max_remainder_sum`，在该分支前提 `max_remainder_sum == 0` 下等价于
`lower_value >= 0`，而除数要求的是 `lower_value > 0`。

但 C-06 的构造里 divisor 同时也是轴长度：divisor 取 0 时轴长度为 0、循环零迭代，
运行期不会真的除零。本文件换成"除数与循环范围解耦"的最小构造：除数 s0 只以乘性系数
（stride 形态）出现在项里，轴长度是另一个符号 s1（下界 1）。此时每项的 max_remainder
仍为 0（除数符号 ⊆ coeff*length 的符号集，ir.py:623-628），命中 lower_value 分支并判可拆。

TC-G-02 记录同一处判定的另一条洞：符号子集只说明"符号被覆盖"，并不蕴含整除，
calculate_max_remainder 却据此直接返回余数 0（`len(in_max_not_in_div_symbols) >= 0` 恒真）。

TC-G-03 记录 ir.py:844-865 的字符串子串判定：`str(max_remainder_sum) in str(divisor)`
即认为 `max_remainder_sum < divisor` 已证明，于是 "s1" in "s10" 就能放行。这条原本想用
"11 个动态维同核"的端到端用例覆盖（test_ds_h_inductor_native_error.py），但 NPU 张量
上限 8 维，该构造无法执行，故改到 L1 直接构造符号名。

本文件用例：
- test_tc_g01_zero_lower_divisor_should_not_split：只锁不变量"判可拆必须已证明
  max_remainder_sum < divisor"，当前实现上 FAILED（不加 xfail）；不直接要求拒绝拆分，
  因为收紧门禁会在"除数与轴长度同源"时误报编译失败，是否拒绝交由实现权衡；
- test_tc_g01_zero_lower_divisor_controls：同构造下的对照（下界为 1 可拆、除数与轴长度
  无关时不可拆），确认判定逻辑本身没问题；
- test_tc_g02_symbol_subset_must_not_claim_zero_remainder：余数不可证为 0 时不得判可拆，
  当前实现上 FAILED（不加 xfail）；
- test_tc_g03_substring_name_should_not_prove_inequality：符号名子串不得冒充
  `max_remainder_sum < divisor` 的证明，当前实现上 FAILED（不加 xfail）；
- test_tc_g03_substring_name_controls：结构完全相同、仅符号名不构成子串时判定正确。
"""
import pytest

sympy = pytest.importorskip("sympy")

from _ds_common import (
    FloorDiv,
    _unevaluated,
    axis,
    make_kernel,
    make_range_tree_nodes,
    npu_ir,
    patch_v,
    plain_sym,
    range_entry,
    requires_ir,
)

pytestmark = [pytest.mark.dynamic_shape_symbol, pytest.mark.ds_l1]


def _floordiv(expr, nodes, symbol_range_map=None):
    kernel = make_kernel(symbol_range_map=symbol_range_map or {}, range_tree_nodes=nodes)
    with patch_v(kernel=kernel):
        return npu_ir.analyze_floordiv_expression(expr, nodes)


@requires_ir
def test_tc_g01_zero_lower_divisor_controls():
    """TC-G-01 对照：下界为 1 可拆；除数与轴长度无关时不可拆（确认判定逻辑本身正确）。"""
    x0, x1 = axis("x0"), axis("x1")
    s0, s1 = plain_sym("s0"), plain_sym("s1")
    # 轴长度是 s1（下界 1，循环非空）；除数 s0 只作为项的乘性系数出现，不充当任何轴长度
    nodes = make_range_tree_nodes({x0: s1, x1: s1})
    expr = _unevaluated(FloorDiv, x0 * s0 + x1 * s0, s0)

    # 对照：下界为 1 时可拆是正确的
    ok = _floordiv(expr, nodes, {"s0": range_entry(1), "s1": range_entry(1)})
    assert ok["can_split"] is True, ok["reason"]
    assert "lower_value=1" in ok["reason"]

    # 结构性证据：除数与轴长度完全无关时进不了 lower_value 分支（max_remainder_sum=inf）
    unrelated = _floordiv(_unevaluated(FloorDiv, x0 + x1, plain_sym("s2")), nodes, {})
    assert unrelated["can_split"] is False, unrelated["reason"]


@requires_ir
@pytest.mark.ds_defect
def test_tc_g01_zero_lower_divisor_should_not_split():
    """TC-G-01 不变量：lower_value 分支判可拆时必须已证明 max_remainder_sum < divisor。

    拆分前提是 Σ(t_i % d) < d；该分支前提 max_remainder_sum == 0，等价于要求 d > 0，
    因此 ir.py:830 的 `lower_value >= max_remainder_sum` 应为严格大于。
    当前实现上本条 FAILED（预期），失败点即 `>=` 应改成 `>`。

    不直接断言 can_split is False：除数与轴长度同源时（下界 0 意味着循环零迭代）收紧门禁
    会误报编译失败，是否拒绝拆分交由实现权衡；本条只锁"不得声称未证明的结论"。
    """
    x0, x1 = axis("x0"), axis("x1")
    s0, s1 = plain_sym("s0"), plain_sym("s1")
    nodes = make_range_tree_nodes({x0: s1, x1: s1})
    expr = _unevaluated(FloorDiv, x0 * s0 + x1 * s0, s0)

    symbol_range_map = {"s0": range_entry(0), "s1": range_entry(1)}
    res = _floordiv(expr, nodes, symbol_range_map)

    max_remainder_sum = res["details"]["max_remainder_sum"]
    assert max_remainder_sum == 0, res["reason"]

    if res["can_split"]:
        lower_value = symbol_range_map["s0"].lower
        assert lower_value > max_remainder_sum, (
            "未证明 max_remainder_sum < divisor 就判可拆: "
            f"lower_value={lower_value}, max_remainder_sum={max_remainder_sum}, "
            f"reason={res['reason']}"
        )


@requires_ir
@pytest.mark.ds_defect
def test_tc_g02_symbol_subset_must_not_claim_zero_remainder():
    """TC-G-02 缺陷：calculate_max_remainder 只校验"除数符号 ⊆ coeff*length 符号"就返回 0
    （ir.py:596-628，其中 `len(in_max_not_in_div_symbols) >= 0` 恒真），未校验整除。

    反例：coeff=s0、length=s1、divisor=s1 → 判余数 0；实际 s0=1、s1=3、k=1 时
    (s0*k) % s1 = 1。FloorDiv 路径有 split_expression 自证兜底，但 ModularIndexing 路径
    按项直接拆（ir.py:1381-1413）、mod 对加法不可分配，门禁放行可能算错索引。
    """
    x0, x1 = axis("x0"), axis("x1")
    s0, s1 = plain_sym("s0"), plain_sym("s1")

    # 数值见证：s0=1、s1=3、k=1 时余数非 0，"余数恒 0"的结论不成立
    assert (1 * 1) % 3 != 0

    claimed = npu_ir.calculate_max_remainder(s0, s1, s1)
    assert claimed != 0, (
        "未证明 divisor | coeff 就判余数 0: "
        f"calculate_max_remainder(coeff=s0, length=s1, divisor=s1) -> {claimed}"
    )

    # 门禁层：余数不可证为 0 时不得判可拆
    nodes = make_range_tree_nodes({x0: s1, x1: s1})
    expr = _unevaluated(FloorDiv, x0 * s0 + x1 * s0, s1)
    res = _floordiv(expr, nodes, {"s0": range_entry(1), "s1": range_entry(1)})
    assert res["can_split"] is False, f"余数不可证为 0 仍判可拆: {res['reason']}"


@requires_ir
def test_tc_g03_substring_name_controls():
    """TC-G-03 对照：结构与缺陷用例完全相同，仅符号名不构成子串时判定正确（不可拆）。"""
    x0, x1 = axis("x0"), axis("x1")
    s2, s10 = plain_sym("s2"), plain_sym("s10")
    nodes = make_range_tree_nodes({x0: s2, x1: s10})
    expr = _unevaluated(FloorDiv, x0 + x1 * s2, s10)

    res = _floordiv(expr, nodes, {"s2": range_entry(1), "s10": range_entry(1)})
    assert res["details"]["max_remainder_sum"] == s2, res["details"]["max_remainder_sum"]
    assert res["can_split"] is False, res["reason"]
    assert "cannot compare" in res["reason"], res["reason"]


@requires_ir
@pytest.mark.ds_defect
def test_tc_g03_substring_name_should_not_prove_inequality():
    """TC-G-03 缺陷：ir.py:844-865 用符号名子串证明 `max_remainder_sum < divisor`。

    判定写成 `str(max_remainder_sum) in str(divisor)`，于是 "s1" in "s10" 就认为
    s1 < s10 已证明。构造：轴 x0 长度 s1、轴 x1 长度 s10，expr = (x0 + x1*s1) // s10。
      - 项 x0：coeff=1、length=s1、divisor=s10 —— 除数符号 ⊋ coeff*length 符号，
        max_remainder = coeff*length = s1（ir.py:629-634）；
      - 项 x1*s1：coeff=s1、length=s10 —— 除数符号 ⊆ coeff*length 符号，判余数 0
        （ir.py:623-628，未校验整除，与 TC-G-02 同一处洞）；
      → max_remainder_sum = s1，divisor = s10，名字子串命中，判可拆。

    数值见证：s1=4、s10=3、x0=2、x1=1 时原式 (2 + 1*4)//3 = 2，拆分后
    (2//3) + (4//3) = 1 —— 拆分确实算错，且被"证明"的 s1 < s10 本身为假。
    """
    x0, x1 = axis("x0"), axis("x1")
    s1, s10 = plain_sym("s1"), plain_sym("s10")

    # 数值见证：所声称的 max_remainder_sum < divisor 为假，且按 split_form 拆分后结果不同
    assert not (4 < 3)
    assert (2 + 1 * 4) // 3 != (2 // 3) + (1 * 4) // 3

    nodes = make_range_tree_nodes({x0: s1, x1: s10})
    expr = _unevaluated(FloorDiv, x0 + x1 * s1, s10)
    res = _floordiv(expr, nodes, {"s1": range_entry(1), "s10": range_entry(1)})

    assert res["details"]["max_remainder_sum"] == s1, res["details"]["max_remainder_sum"]
    assert res["can_split"] is False, (
        "以符号名子串冒充 max_remainder_sum < divisor 的证明: "
        f"max_remainder_sum={res['details']['max_remainder_sum']}, "
        f"divisor={res['details']['divisor']}, reason={res['reason']}"
    )
