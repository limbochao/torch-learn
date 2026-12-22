# -*- coding: utf-8 -*-
"""DS-A 符号范围产生（对应测试设计 TC-A-01 ~ TC-A-05）。

覆盖 ir.py：remove_zero_terms_impl(470)、build_symbolvar_data(1700)。
"""
from types import SimpleNamespace

import pytest

sympy = pytest.importorskip("sympy")

from _ds_common import (
    FloorDiv,
    ValueRanges,
    axis,
    call_or_skip,
    make_graph,
    make_kernel,
    make_range_tree_nodes,
    make_shape_env,
    npu_ir,
    patch_v,
    requires_ir,
    sym,
)

pytestmark = [pytest.mark.dynamic_shape_symbol, pytest.mark.ds_l1]


@requires_ir
def test_tc_a01_build_symbolvar_data_collects_axis_length_and_range():
    """TC-A-01 范围表收录规则：轴符号 -> length，length 符号 -> var_to_range 范围。"""
    x0, s0 = axis("x0"), sym("s0")
    value_range = ValueRanges(2, 10)
    kernel = make_kernel(range_tree_nodes=make_range_tree_nodes({x0: s0}))
    shape_env = SimpleNamespace(var_to_range={s0: value_range}, get_axioms=lambda: ())

    with patch_v(kernel=kernel, graph=make_graph(shape_env)):
        dim_map, axiom_map, range_map = npu_ir.build_symbolvar_data({"0": x0})

    assert dim_map == {"x0": s0}, "轴符号应按 name 收录其 length"
    assert axiom_map == {}, "无匹配恒等式时应为空"
    assert range_map == {"s0": value_range}, "length 符号应取 shape_env.var_to_range"


@requires_ir
def test_tc_a02_unregistered_symbol_falls_back_to_unbounded():
    """TC-A-02 未收录符号获得 (0, +inf)：无法证明恒零，FloorDiv 必须保留。"""
    x0, s9 = axis("x0"), sym("s9")
    expr = FloorDiv(s9 * x0, sympy.Integer(2560))

    with patch_v(graph=make_graph(make_shape_env())):
        out = call_or_skip(
            npu_ir.remove_zero_terms_impl, expr, {x0: sympy.Integer(4)}
        )

    assert out.has(FloorDiv), "未收录符号无上界，恒零项不应被消除"


@requires_ir
@pytest.mark.ds_defect
def test_tc_a03_missing_var_to_range_should_not_crash():
    """TC-A-03 缺陷：build_symbolvar_data 直接下标 var_to_range（ir.py:1721/1724），缺项抛 KeyError。"""
    x0, s0 = axis("x0"), sym("s0")
    kernel = make_kernel(range_tree_nodes=make_range_tree_nodes({x0: s0}))
    shape_env = SimpleNamespace(var_to_range={}, get_axioms=lambda: ())

    with patch_v(kernel=kernel, graph=make_graph(shape_env)):
        try:
            npu_ir.build_symbolvar_data({"0": x0})
        except KeyError as exc:
            pytest.fail(f"var_to_range 缺条目时直接抛 KeyError，未做兜底: {exc!r}")


@requires_ir
def test_tc_a04_axis_range_overrides_shape_env_range():
    """TC-A-04 两套范围：var_ranges 里的轴范围必须覆盖 shape_env.var_to_range 的旧值。"""
    x0, x1 = axis("x0"), axis("x1")
    expr = FloorDiv(320 * x0 + x1, sympy.Integer(2560))
    env = make_shape_env({x0: ValueRanges(0, 100), x1: ValueRanges(0, 100)})

    with patch_v(graph=make_graph(env)):
        out = call_or_skip(
            npu_ir.remove_zero_terms_impl,
            expr,
            {x0: sympy.Integer(8), x1: sympy.Integer(8)},
        )

    # 轴范围 (0,7)：320*7+7 = 2247 < 2560 -> 恒零；若沿用 (0,100) 则 32100 > 2560
    assert out == 0, "var_ranges 的轴范围未生效"


@requires_ir
def test_tc_a05_zero_term_elimination_three_states():
    """TC-A-05 恒零项消除三态：可证恒零 / 范围不足保留 / 含未收录符号保留。"""
    x0, x1, s9 = axis("x0"), axis("x1"), sym("s9")
    env = make_shape_env()

    with patch_v(graph=make_graph(env)):
        provable = call_or_skip(
            npu_ir.remove_zero_terms_impl,
            FloorDiv(320 * x0 + x1, sympy.Integer(2560)),
            {x0: sympy.Integer(8), x1: sympy.Integer(8)},
        )
        not_provable = call_or_skip(
            npu_ir.remove_zero_terms_impl,
            FloorDiv(320 * x0 + x1, sympy.Integer(2560)),
            {x0: sympy.Integer(8), x1: sympy.Integer(2560)},
        )
        with_unbounded = call_or_skip(
            npu_ir.remove_zero_terms_impl,
            FloorDiv(s9 * x0, sympy.Integer(2560)),
            {x0: sympy.Integer(4)},
        )

    assert provable == 0 and not provable.has(FloorDiv)
    assert not_provable.has(FloorDiv), "上界 4799 > 2560，不应消除"
    assert with_unbounded.has(FloorDiv), "含未收录符号，不应消除"
