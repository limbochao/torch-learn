# -*- coding: utf-8 -*-
"""DS-C 索引符号运算（对应测试设计 TC-C-01 ~ TC-C-12）。

覆盖 ir.py：calculate_max_remainder(584)、analyze_floordiv_expression(710)、
analyze_modular_expression(896)、_floor_div_terms_do_not_carry(1305)、
simplify_index_max_and_mod(1673)。
"""
import pytest

sympy = pytest.importorskip("sympy")

from _ds_common import (
    FloorDiv,
    Max,
    ModularIndexing,
    ValueRangeError,
    axis,
    make_kernel,
    make_range_tree_nodes,
    max2,
    maxn,
    npu_ir,
    patch_v,
    plain_sym,
    range_entry,
    requires_ir,
    sym,
)
from types import SimpleNamespace

pytestmark = [pytest.mark.dynamic_shape_symbol, pytest.mark.ds_l1]

DEFECT_LOWER_ZERO = "divisor/mod 下界为 0 仍判可拆（除零风险），DTS2612030004167 修复后仍未覆盖"


def _simplify(expr, symbol_range_map):
    with patch_v(kernel=make_kernel(symbol_range_map=symbol_range_map)):
        return npu_ir.simplify_index_max_and_mod(expr)


def _floordiv(expr, nodes, symbol_range_map=None):
    kernel = make_kernel(symbol_range_map=symbol_range_map or {}, range_tree_nodes=nodes)
    with patch_v(kernel=kernel):
        return npu_ir.analyze_floordiv_expression(expr, nodes)


def _modular(expr, nodes, symbol_range_map=None):
    kernel = make_kernel(symbol_range_map=symbol_range_map or {}, range_tree_nodes=nodes)
    with patch_v(kernel=kernel):
        return npu_ir.analyze_modular_expression(expr, nodes)


# ---------------------------------------------------------------- C-01 ~ C-05
@requires_ir
@pytest.mark.parametrize(
    "lower,upper,const,expected",
    [
        (0, None, 0, "symbol"),
        (1, None, 1, "symbol"),
        (2, None, 2, "symbol"),
        (2, None, 1, "symbol"),
        (5, None, 3, "symbol"),
        (0, 1, 1, "const"),
        (0, 8, 1, "keep"),
    ],
)
def test_tc_c01_max_uses_both_bounds(lower, upper, const, expected):
    """TC-C-01 修复后：lower >= const 返回符号，upper <= const 返回常数，否则保留 Max。"""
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
def test_tc_c02_max_argument_order_symmetric():
    """TC-C-02 Max 两参数顺序无关：实现先把 Integer 换到 constant 位（ir.py:1686-1687）。"""
    s0 = plain_sym("s0")
    assert _simplify(max2(s0, sympy.Integer(1)), {"s0": range_entry(2)}) == s0
    assert _simplify(max2(sympy.Integer(1), s0), {"s0": range_entry(2)}) == s0
    assert _simplify(max2(sympy.Integer(0), s0), {"s0": range_entry(0)}) == s0


@requires_ir
def test_tc_c03_recursion_only_through_add_and_mul():
    """TC-C-03 非标准形态：只沿 Add/Mul 递归，FloorDiv 内部的 Max 不化简。"""
    s0, s1 = plain_sym("s0"), plain_sym("s1")
    smap = {"s0": range_entry(0), "s1": range_entry(0)}

    assert _simplify(s0 + max2(s1, sympy.Integer(0)), smap) == s0 + s1
    assert _simplify(sympy.Integer(2) * max2(s0, sympy.Integer(0)), smap) == 2 * s0

    nested = FloorDiv(max2(s0, sympy.Integer(0)), sympy.Integer(2))
    out = _simplify(nested, smap)
    assert out.has(Max), "FloorDiv 内部的 Max 未被化简（缺口记录）"


@requires_ir
@pytest.mark.ds_baseline
def test_tc_c04_python_int_coeff_returns_inf():
    """TC-C-04 基线：coeff 为 python int 时走保守分支，符号 length + 整数 divisor 返回 inf。"""
    s0 = plain_sym("s0")
    assert npu_ir.calculate_max_remainder(1, s0, sympy.Integer(8)) == float("inf")


@requires_ir
@pytest.mark.ds_defect
def test_tc_c04_sympy_integer_coeff_should_not_raise():
    """TC-C-04 缺陷：coeff 为 sympy.Integer 时 `length-1 >= period-1` 关系式无法求值，抛 TypeError。"""
    s0 = plain_sym("s0")
    try:
        npu_ir.calculate_max_remainder(sympy.Integer(2), s0, sympy.Integer(8))
    except TypeError as exc:
        pytest.fail(f"sympy.Integer coeff 触发未求值关系式 bool()，直接抛 TypeError: {exc!r}")


@requires_ir
@pytest.mark.ds_baseline
def test_tc_c05_max_three_args_kept():
    """TC-C-05 基线：非两参数 Max（len(args) != 2）原样返回，不再解包抛异常。"""
    s0, s1 = plain_sym("s0"), plain_sym("s1")
    expr = maxn(s0, s1, sympy.Integer(2))
    assert _simplify(expr, {"s0": range_entry(1), "s1": range_entry(1)}) == expr


# ---------------------------------------------------------------- C-06 ~ C-08
@requires_ir
@pytest.mark.ds_defect
def test_tc_c06_symbol_divisor_lower_zero_should_not_split():
    """TC-C-06 缺陷：divisor 下界为 0 时仍判可拆（除零风险），要求不可拆。"""
    x0, x1, s0 = axis("x0"), axis("x1"), sym("s0")
    nodes = make_range_tree_nodes({x0: s0, x1: s0})
    res = _floordiv(FloorDiv(x0 + x1, s0), nodes, {"s0": range_entry(0)})
    assert res["can_split"] is False, f"{DEFECT_LOWER_ZERO}: {res['reason']}"


@requires_ir
def test_tc_c06_control_lower_one_is_splittable():
    """TC-C-06 对照：divisor 下界为 1 时 max_remainder_sum=0 < 1，可拆正确。"""
    x0, x1, s0 = axis("x0"), axis("x1"), sym("s0")
    nodes = make_range_tree_nodes({x0: s0, x1: s0})
    res = _floordiv(FloorDiv(x0 + x1, s0), nodes, {"s0": range_entry(1)})
    assert res["can_split"] is True


@requires_ir
@pytest.mark.ds_defect
def test_tc_c07_symbol_mod_lower_zero_should_not_split():
    """TC-C-07 缺陷：mod 为符号且下界为 0 时仍判可拆，要求不可拆。"""
    x0, x1, s0 = axis("x0"), axis("x1"), sym("s0")
    nodes = make_range_tree_nodes({x0: s0, x1: s0})
    expr = ModularIndexing(x0 + x1, sympy.Integer(1), s0)
    res = _modular(expr, nodes, {"s0": range_entry(0)})
    assert res["can_split"] is False, f"{DEFECT_LOWER_ZERO}: {res['reason']}"


@requires_ir
@pytest.mark.parametrize(
    "length,divisor,expected",
    [
        ("s0*s1", "s0", 0),      # max 符号集 ⊇ divisor -> 0
        ("s0", "s0", 0),         # 相等 -> 0
        ("s0", "s0*s1", "s0"),   # divisor ⊋ max -> coeff*length
    ],
)
def test_tc_c08_symbol_set_relations(length, divisor, expected):
    """TC-C-08 符号集关系三态（ir.py:619-634）。"""
    s0, s1 = plain_sym("s0"), plain_sym("s1")
    length_expr = sympy.sympify(length, locals={"s0": s0, "s1": s1})
    divisor_expr = sympy.sympify(divisor, locals={"s0": s0, "s1": s1})
    expected_expr = 0 if expected == 0 else s0
    assert npu_ir.calculate_max_remainder(1, length_expr, divisor_expr) == expected_expr


@requires_ir
def test_tc_c08_cross_symbols_compare_lower_only():
    """TC-C-08 交叉符号：两个符号都在范围表时只比较 lower（ir.py:636-645）。"""
    s0, s1 = plain_sym("s0"), plain_sym("s1")

    with patch_v(kernel=make_kernel(symbol_range_map={"s0": range_entry(1), "s1": range_entry(2)})):
        assert npu_ir.calculate_max_remainder(1, s0, s1) == s0
    with patch_v(kernel=make_kernel(symbol_range_map={"s0": range_entry(3), "s1": range_entry(2)})):
        assert npu_ir.calculate_max_remainder(1, s0, s1) == s1
    with patch_v(kernel=make_kernel(symbol_range_map={"s0": range_entry(1)})):
        assert npu_ir.calculate_max_remainder(1, s0, s1) == float("inf")


@requires_ir
def test_tc_c08_cross_mul_symbols_return_inf():
    """TC-C-08 交叉 Mul 符号：无法比较，返回 inf（不可拆）。"""
    s0, s1, s2 = sym("s0"), sym("s1"), sym("s2")
    assert npu_ir.calculate_max_remainder(1, s0 * s1, s1 * s2) == float("inf")


@requires_ir
@pytest.mark.parametrize(
    "coeff,length,divisor,expected",
    [
        (sympy.Integer(2), sympy.Integer(4), sympy.Integer(8), 6),  # 覆盖整个周期
        (sympy.Integer(3), sympy.Integer(2), sympy.Integer(8), 3),  # 未覆盖周期
        (sympy.Integer(0), sympy.Integer(4), sympy.Integer(8), 0),  # 系数为 0
    ],
)
def test_tc_c08_integer_gcd_branch(coeff, length, divisor, expected):
    """TC-C-08 整数 gcd/period 分支（ir.py:669-707）基线。"""
    assert npu_ir.calculate_max_remainder(coeff, length, divisor) == expected


# ---------------------------------------------------------------- C-09 ~ C-12
@requires_ir
@pytest.mark.ds_defect
def test_tc_c09_substring_false_positive_floordiv():
    """TC-C-09 缺陷：字符串包含误判，max_remainder_sum=s1 被当成 s10 的子串 -> 误判可拆。"""
    x0, x1 = axis("x0"), axis("x1")
    s1, s10 = sym("s1"), sym("s10")
    nodes = make_range_tree_nodes({x0: s10, x1: s1})
    res = _floordiv(
        FloorDiv(x0 + x1, s10), nodes, {"s1": range_entry(1), "s10": range_entry(2)}
    )
    assert res["can_split"] is False, f"s1 与 s10 无大小关系，字符串子串误判可拆: {res['reason']}"
    assert res["details"]["max_remainder_sum"] == s1


@requires_ir
def test_tc_c09_control_unrelated_name_not_splittable():
    """TC-C-09 对照：divisor 名为 s2 时不构成子串，判不可拆。"""
    x0, x1 = axis("x0"), axis("x1")
    s1, s2 = sym("s1"), sym("s2")
    nodes = make_range_tree_nodes({x0: s2, x1: s1})
    res = _floordiv(
        FloorDiv(x0 + x1, s2), nodes, {"s1": range_entry(1), "s2": range_entry(2)}
    )
    assert res["can_split"] is False


@requires_ir
@pytest.mark.ds_defect
def test_tc_c10_substring_false_positive_modular():
    """TC-C-10 缺陷：modular 版字符串包含误判（ir.py:1114-1135）。"""
    x0, x1 = axis("x0"), axis("x1")
    s1, s10 = sym("s1"), sym("s10")
    nodes = make_range_tree_nodes({x0: s10, x1: s1})
    expr = ModularIndexing(x0 + x1, sympy.Integer(1), s10)
    res = _modular(expr, nodes, {"s1": range_entry(1), "s10": range_entry(2)})
    assert res["can_split"] is False, f"s1 与 s10 无大小关系，字符串子串误判可拆: {res['reason']}"


@requires_ir
def test_tc_c11_carry_detection_cases():
    """TC-C-11 进位判定 _floor_div_terms_do_not_carry：静态非正 / 非整数项 / 单项 / 两项。"""
    x0, x1 = axis("x0"), axis("x1")
    nodes = make_range_tree_nodes({x0: sympy.Integer(8), x1: sympy.Integer(8)})
    kernel = make_kernel(range_tree_nodes=nodes)
    divisor = sympy.Integer(8)

    with patch_v(kernel=kernel, graph=SimpleNamespace(sizevars=_sizevars(gt=False))):
        assert npu_ir._floor_div_terms_do_not_carry([x0], divisor) is False

    with patch_v(kernel=kernel, graph=SimpleNamespace(sizevars=_sizevars())):
        assert npu_ir._floor_div_terms_do_not_carry([sympy.Symbol("y")], divisor) is False

    with patch_v(kernel=kernel, graph=SimpleNamespace(sizevars=_sizevars())):
        assert npu_ir._floor_div_terms_do_not_carry([x0], divisor) is True

    with patch_v(kernel=kernel, graph=SimpleNamespace(sizevars=_sizevars())):
        assert npu_ir._floor_div_terms_do_not_carry([x0, x1], divisor) is False


@requires_ir
@pytest.mark.ds_defect
def test_tc_c11_exception_should_not_be_swallowed():
    """TC-C-11 缺陷：ValueRangeError 被静默吞成 False（ir.py:1331-1332），要求向上抛出。"""
    x0 = axis("x0")
    nodes = make_range_tree_nodes({x0: sympy.Integer(8)})
    kernel = make_kernel(range_tree_nodes=nodes)
    sizevars = _sizevars(lt_raises=ValueRangeError("boom"))
    with patch_v(kernel=kernel, graph=SimpleNamespace(sizevars=sizevars)):
        try:
            out = npu_ir._floor_div_terms_do_not_carry([x0], sympy.Integer(8))
        except ValueRangeError:
            return  # 正确行为：异常向上抛出
    pytest.fail(
        f"ValueRangeError 被静默吞掉，函数返回 {out!r}（ir.py:1331-1332），要求向上抛出"
    )


@requires_ir
@pytest.mark.ds_defect
def test_tc_c12_analyze_should_not_raise_typeerror():
    """TC-C-12 缺陷：analyze 层不捕获 TypeError，2*x0（符号 length + 整数 divisor）直接向上抛。"""
    x0, x1 = axis("x0"), axis("x1")
    s0, s1 = plain_sym("s0"), plain_sym("s1")
    nodes = make_range_tree_nodes({x0: s0, x1: s1})
    try:
        _floordiv(FloorDiv(2 * x0 + x1, sympy.Integer(8)), nodes)
    except TypeError as exc:
        pytest.fail(f"analyze_floordiv_expression 未处理未求值关系式，TypeError 直接向上抛: {exc!r}")


def _sizevars(**kwargs):
    from _ds_common import FakeSizevars

    return FakeSizevars(**kwargs)
