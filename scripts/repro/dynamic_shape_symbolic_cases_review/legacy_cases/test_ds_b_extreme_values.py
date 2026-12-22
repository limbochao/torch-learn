# -*- coding: utf-8 -*-
"""DS-B 极值（对应测试设计 TC-B-01 ~ TC-B-06）。

覆盖 ir.py：simplify_index_max_and_mod（修复后 1673-1697；修复前 1618-1646 只比下界）。

修复后语义：
1. 只处理两参数 Max，首个参数是 Integer 时交换，参数顺序无关；
2. 符号不在 symbol_range_map（实现用 .get(..., None)）→ 原样返回，不抛 KeyError；
3. lower >= constant → 返回符号；
4. upper <= constant → 返回常数；
5. 其余情况保留 Max；上下界是符号时也不抛异常（实现用 `is True` / `is sympy.true` 身份判断）。

注意：torch 的 Max/Min 在构造期按符号假设折叠，极值用例统一用 plain_sym
（对应 .item() 产生的 unbacked 符号，symbolic_shapes.py:4933-4937）。
"""

from types import SimpleNamespace

import pytest

sympy = pytest.importorskip("sympy")

from _ds_common import (  # noqa: E402
    Max,
    bare,
    make_kernel,
    max2,
    maxn,
    min2,
    npu_ir,
    patch_v,
    plain_sym,
    range_entry,
    requires_ir,
    size_sym,
    sym,
)

pytestmark = [pytest.mark.dynamic_shape_symbol, pytest.mark.ds_l1]


def _simplify(expr, symbol_range_map):
    with patch_v(kernel=make_kernel(symbol_range_map=symbol_range_map)):
        return npu_ir.simplify_index_max_and_mod(expr)


@requires_ir
@pytest.mark.ds_baseline
def test_tc_b01_sympy_precollapse_depends_on_assumptions():
    """TC-B-01 基线：符号假设决定 Max 是否在构造期就被 sympy 折叠。"""
    nonneg = size_sym("s0")
    positive = sym("s0")

    zero = Max(nonneg, sympy.Integer(0))
    assert not isinstance(zero, Max) and zero == nonneg

    one = Max(nonneg, sympy.Integer(1))
    assert isinstance(one, Max) and len(one.args) == 2

    folded = Max(positive, sympy.Integer(1))
    assert not isinstance(folded, Max)


@requires_ir
@pytest.mark.parametrize(
    "lower,upper,const,expected",
    [
        (0, None, 0, "symbol"),  # lower >= const
        (1, None, 1, "symbol"),
        (2, None, 1, "symbol"),
        (5, None, 3, "symbol"),
        (2, 8, 2, "symbol"),
        (0, 1, 1, "const"),  # upper <= const
        (0, 1, 2, "const"),
        (0, 8, 1, "keep"),  # 两个界都判不出来
        (2, 8, 3, "keep"),
    ],
)
def test_tc_b01_decision_matrix(lower, upper, const, expected):
    """TC-B-01/02/03 判定矩阵：lower >= const 返回符号，upper <= const 返回常数，否则保留 Max。"""
    s0 = plain_sym("s0")
    expr = max2(s0, sympy.Integer(const))
    out = _simplify(expr, {"s0": range_entry(lower, upper)})

    if expected == "symbol":
        assert out == s0
    elif expected == "const":
        assert out == const
    else:
        assert out == expr


@requires_ir
def test_tc_b01_extreme_zero_returns_symbol():
    """TC-B-01 极值 0：lower=0 时 Max(s0, 0) 返回符号（修复后不再错误返回 0）。"""
    s0 = plain_sym("s0")
    assert _simplify(max2(s0, sympy.Integer(0)), {"s0": range_entry(0)}) == s0


@requires_ir
def test_tc_b02_extreme_one_returns_symbol():
    """TC-B-02 极值 1：lower >= 1 时 Max(s0, 1) 返回符号。"""
    s0 = plain_sym("s0")
    assert _simplify(max2(s0, sympy.Integer(1)), {"s0": range_entry(1)}) == s0
    assert _simplify(max2(s0, sympy.Integer(1)), {"s0": range_entry(2)}) == s0


@requires_ir
def test_tc_b02_control_constant_below_lower_keeps_symbol():
    """TC-B-02 对照：常数小于下界时同样走 lower 分支返回符号。"""
    s0 = plain_sym("s0")
    assert _simplify(max2(s0, sympy.Integer(1)), {"s0": range_entry(5)}) == s0


@requires_ir
def test_tc_b03_upper_bound_decides_constant():
    """TC-B-03 上界参与判定：upper <= constant 返回常数，upper 判不出时保留 Max。"""
    s0 = plain_sym("s0")
    assert _simplify(max2(s0, sympy.Integer(1)), {"s0": range_entry(0, 1)}) == 1
    assert _simplify(max2(s0, sympy.Integer(2)), {"s0": range_entry(0, 1)}) == 2

    kept = max2(s0, sympy.Integer(1))
    assert _simplify(kept, {"s0": range_entry(0, 8)}) == kept


@requires_ir
@pytest.mark.ds_baseline
def test_tc_b03_both_bounds_are_required():
    """TC-B-03 基线：实现同时读 lower 与 upper，条目 upper 为 None 时抛 TypeError。"""
    s0 = plain_sym("s0")
    with pytest.raises(TypeError):
        _simplify(max2(s0, sympy.Integer(1)), {"s0": SimpleNamespace(lower=0, upper=None)})


@requires_ir
def test_tc_b04_symbol_not_in_range_map_keeps_expr():
    """TC-B-04 符号不在 symbol_range_map 时原样返回（.get(..., None)，不抛 KeyError）。"""
    s0 = plain_sym("s0")
    expr = max2(s0, sympy.Integer(0))
    assert _simplify(expr, {}) == expr


@requires_ir
def test_tc_b04_non_matching_max_shapes_kept():
    """TC-B-04 补充：非两参数 / 非(符号, 整数) 组合一律原样返回。"""
    s0, s1 = plain_sym("s0"), plain_sym("s1")
    smap = {"s0": range_entry(2), "s1": range_entry(2)}

    two_symbols = max2(s0, s1)
    assert _simplify(two_symbols, smap) == two_symbols

    three_args = maxn(s0, s1, sympy.Integer(2))
    assert _simplify(three_args, smap) == three_args


@requires_ir
@pytest.mark.ds_baseline
def test_tc_b05_illegal_range_behavior_recorded():
    """TC-B-05 基线（原 ds_defect 断言已移除）：非法区间 lower > upper 行为未定义，仅记录现状。

    真实调用链路中 symbol_range_map 条目来自 shape_env.var_to_range，值是
    torch 的 ValueRanges(lower, upper)，其构造期即校验 lower <= upper 并抛
    ValueRangeError，因此本用例用 SimpleNamespace 构造的非法区间在生产路径
    不可达。需求/问题单也未要求该函数做区间合法性校验，故不作为缺陷断言，
    仅记录当前实现会按 lower >= constant 分支静默返回符号。
    """
    s0 = plain_sym("s0")
    out = _simplify(max2(s0, sympy.Integer(3)), {"s0": range_entry(5, 1)})
    assert out == s0  # 现状：无校验，lower=5 >= 3 命中下界分支返回符号 s0


@requires_ir
@pytest.mark.ds_baseline
def test_tc_b06_symbolic_bounds_keep_expr():
    """TC-B-06 基线：符号化上下界不抛异常（身份判断），保留 Max。"""
    s0 = plain_sym("s0")
    expr = max2(s0, sympy.Integer(0))
    assert _simplify(expr, {"s0": range_entry(bare("s1"), bare("s2"))}) == expr


@requires_ir
def test_tc_b06_min_is_not_simplified():
    """TC-B-06 补充：实现只处理 Max，Min 原样返回（缺口记录）。"""
    s0 = plain_sym("s0")
    expr = min2(s0, sympy.Integer(1))
    assert _simplify(expr, {"s0": range_entry(2)}) == expr
