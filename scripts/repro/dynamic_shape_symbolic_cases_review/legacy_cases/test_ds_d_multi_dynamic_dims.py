# -*- coding: utf-8 -*-
"""DS-D 多动态维组合（对应测试设计 TC-D-01 ~ TC-D-06 的 L1 部分）。

TC-D-07 ~ TC-D-14（grouped autotune 降级 / 分桶 / 代表 shape / group id）依赖
split_tiling、symbolic_grouping 与运行期分发，放在 test_l3_dynamic_shape_e2e.py。
"""
import pytest

sympy = pytest.importorskip("sympy")

from _ds_common import (
    FloorDiv,
    axis,
    make_kernel,
    make_range_tree_nodes,
    npu_ir,
    patch_v,
    range_entry,
    requires_ir,
    sym,
)

pytestmark = [pytest.mark.dynamic_shape_symbol, pytest.mark.ds_l1]


def _floordiv(expr, nodes, symbol_range_map=None):
    kernel = make_kernel(symbol_range_map=symbol_range_map or {}, range_tree_nodes=nodes)
    with patch_v(kernel=kernel):
        return npu_ir.analyze_floordiv_expression(expr, nodes)


@requires_ir
def test_tc_d01_single_dynamic_dim_needs_no_split():
    """TC-D-01 单动态维：num_symbols < 2 直接判可拆（ir.py:745-748）。"""
    x0, s0 = axis("x0"), sym("s0")
    nodes = make_range_tree_nodes({x0: s0})
    res = _floordiv(FloorDiv(x0, s0), nodes)
    assert res["can_split"] is True
    assert "num_symbols" in res["reason"]


@requires_ir
def test_tc_d02_two_dynamic_dims_splittable():
    """TC-D-02 双动态维：s1*x0 + x1 除以 s0*s1，符号集包含关系成立 -> 可拆。"""
    x0, x1 = axis("x0"), axis("x1")
    s0, s1 = sym("s0"), sym("s1")
    nodes = make_range_tree_nodes({x0: s0, x1: s1})
    res = _floordiv(FloorDiv(s1 * x0 + x1, s0 * s1), nodes)
    assert res["can_split"] is True, res["reason"]


@requires_ir
def test_tc_d03_three_dynamic_dims_not_splittable():
    """TC-D-03 三动态维：余数和含多符号且不构成 divisor 子串 -> 不可拆。"""
    x0, x1, x2 = axis("x0"), axis("x1"), axis("x2")
    s0, s1, s2 = sym("s0"), sym("s1"), sym("s2")
    nodes = make_range_tree_nodes({x0: s0, x1: s1, x2: s2})
    res = _floordiv(FloorDiv(s1 * x0 + s2 * x1 + x2, s0 * s1 * s2), nodes)
    assert res["can_split"] is False, res["reason"]
    # num_symbols 统计 dividend 的全部自由符号：3 个轴符号 + 2 个 length 符号
    assert res["details"]["num_symbols"] == 5


@requires_ir
@pytest.mark.ds_defect
def test_tc_d04_multi_axis_symbol_in_one_term_keeps_only_one():
    """TC-D-04 缺陷：项内多轴符号只保留一个轴符号、系数恒为 1，另一轴范围被静默丢弃。"""
    x0, x1, x2 = axis("x0"), axis("x1"), axis("x2")
    s0, s1, s2 = sym("s0"), sym("s1"), sym("s2")
    nodes = make_range_tree_nodes({x0: s0, x1: s1, x2: s2})
    smap = {"s0": range_entry(1), "s1": range_entry(1), "s2": range_entry(2)}

    res = _floordiv(FloorDiv(x0 * x1 + x2, s0), nodes, smap)

    terms = res.get("details", {}).get("term_details", [])
    # sympy 的 Add 参数顺序不保证（x2 可能排在 x0*x1 前面），按 term 内容定位多轴项
    multi = [
        t
        for t in terms
        if t.get("term") is not None and t["term"].has(x0) and t["term"].has(x1)
    ]
    first = multi[0] if multi else {}
    # 正确行为：项内多轴符号无法给出可信余数上界，必须判不可拆，而不是静默丢掉一个轴
    assert res["can_split"] is False, (
        "项内多轴符号被静默丢弃一个（保留 symbol={symbol}, coeff={coeff}, length={length}），"
        "余数上界不可信却仍判可拆: {reason}".format(
            symbol=first.get("symbol"),
            coeff=first.get("coeff"),
            length=first.get("length"),
            reason=res["reason"],
        )
    )


@requires_ir
def test_tc_d05_low_dims_pending_source_review():
    """TC-D-05 low_dims 收集与空 low_dims 回退（split_tiling.py:1051/1077）待逐行复核后补齐。"""
    pytest.skip("需复核 split_tiling.find_lowest_dimension / 空 low_dims warning 回退的调用契约")


@requires_ir
def test_tc_d06_axis_order_pending_source_review():
    """TC-D-06 轴排序（split_tiling.py:437/454/617）待逐行复核后补齐。"""
    pytest.skip("需复核 split_tiling 动态轴选取与排序的调用契约")
