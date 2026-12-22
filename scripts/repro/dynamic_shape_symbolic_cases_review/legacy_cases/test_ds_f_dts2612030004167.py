# -*- coding: utf-8 -*-
"""DS-F 漏测回归专项（对应测试设计 TC-F-01 ~ TC-F-03，问题单 DTS2612030004167）。

修复前根因：simplify_index_max_and_mod 只比较下界，常数落在 [lower, +inf) 中间时被错误
化简为常数。当前实现已同时比较上下界（lower >= const 返回符号、upper <= const 返回常数），
本模块为回归断言：Max 不得再退化为常数，同时上界判定仍生效。
"""
import pytest

sympy = pytest.importorskip("sympy")

from _ds_common import (
    compile_and_run,
    make_kernel,
    make_transposed_model,
    max2,
    npu_ir,
    patch_v,
    plain_sym,
    range_entry,
    requires_ir,
    requires_npu_device,
)

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.dynamic_shape_symbol]


def _simplify(expr, symbol_range_map):
    with patch_v(kernel=make_kernel(symbol_range_map=symbol_range_map)):
        return npu_ir.simplify_index_max_and_mod(expr)


@requires_ir
@pytest.mark.ds_l1
def test_tc_f01_max_keeps_symbol_when_lower_reaches_const():
    """TC-F-01 函数级回归：lower >= const 时 Max(s0, const) 必须返回符号 s0。

    修复前只比较下界的实现会把 lower=1、const=1 的 Max(s0, 1) 错误化简为常数 1。
    """
    s0 = plain_sym("s0")
    assert _simplify(max2(s0, sympy.Integer(1)), {"s0": range_entry(1)}) == s0
    assert _simplify(max2(s0, sympy.Integer(0)), {"s0": range_entry(0)}) == s0
    assert _simplify(max2(s0, sympy.Integer(1)), {"s0": range_entry(2)}) == s0


@requires_ir
@pytest.mark.ds_l1
def test_tc_f01_control_upper_bound_still_collapses():
    """TC-F-01 对照：上界判定仍生效，upper <= const 时返回常数（修复未过度保守）。"""
    s0 = plain_sym("s0")
    assert _simplify(max2(s0, sympy.Integer(1)), {"s0": range_entry(0, 1)}) == 1
    assert _simplify(max2(s0, sympy.Integer(2)), {"s0": range_entry(0, 1)}) == 2


@requires_npu_device
@pytest.mark.ds_l2
def test_tc_f02_generated_code_has_no_residual_max(npu_device):
    """TC-F-02 生成代码级：动态 shape 转置视图的 load/store 索引中不应残留 Max。"""
    model = make_transposed_model()
    x = torch.randn(8, 16, device=npu_device)

    out, codes = compile_and_run(model, x, dynamic=True)

    assert codes, "未获取到生成代码"
    index_lines = [
        line
        for code in codes
        for line in code.splitlines()
        if "tl.load" in line or "tl.store" in line
    ]
    assert index_lines, "未找到 load/store 索引行"
    assert not any("Max(" in line for line in index_lines), "索引中残留未化简的 Max"
    torch.testing.assert_close(out, model(x), rtol=2e-2, atol=2e-2)


@requires_npu_device
@pytest.mark.ds_l3
@pytest.mark.parametrize("u2", [0, 1, 2, 4096])
@pytest.mark.parametrize("u3", [0, 1, 2, 4096])
def test_tc_f03_end_to_end_shape_combinations(u2, u3, npu_device):
    """TC-F-03 端到端：两个动态维取 {0,1,2,4096} 共 16 组合，编译结果与 eager 对拍。"""
    model = make_transposed_model()
    x = torch.randn(u2, u3, device=npu_device)

    out, _ = compile_and_run(model, x, dynamic=True)

    torch.testing.assert_close(out, model(x), rtol=2e-2, atol=2e-2)
