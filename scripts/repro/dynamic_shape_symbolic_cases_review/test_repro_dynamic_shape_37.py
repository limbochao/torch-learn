"""Full 37-failure reproduction suite for the dynamic-shape symbolic review.

Target:
    torch_npu._inductor.codegen (refactored axis_analysis / split_tiling /
    access_facts / cpp_wrapper_npu)

Scope:
    These 37 unit-level cases reproduce every recorded failure. They include
    four invalid expectations called out by the review. The original
    test_r1_* through test_r7_* files and their passing cases were unavailable,
    so coverage is limited to this archived failure reproduction set.

Run on NPU_A5 in the pta_213_case environment after clearing the cache:
    rm -rf /tmp/torchinductor*
    export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_dynamic_shape_recheck_v213_20261228
    pytest -v --tb=line scripts/repro/dynamic_shape_symbolic_cases_review/test_repro_dynamic_shape_37.py
"""

import pytest
import sympy
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.utils import IndentedBuffer
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from torch_npu._inductor.codegen.access_facts import (
    AxisStride,
    CannotPlanAccess,
    analyze_access_strides,
    bind_indirect_axes,
)
from torch_npu._inductor.codegen.axis_analysis import NPUAxisAnalyzer
from torch_npu._inductor.codegen.codegen_contracts import (
    CoordinatePlan,
    ExpressionRewrite,
    IndirectBinding,
    NodeCoordinateMap,
)
from torch_npu._inductor.codegen.cpp_wrapper_npu import DeferredNpuTritonCallWrapper
from torch_npu._inductor.codegen.split_tiling import (
    CannotPlanRoots,
    SplitTiling,
    _AxisSelection,
    _low_axis_ids,
)

CONTRACT_ERRORS = (ValueError, CannotPlanAccess, CannotPlanRoots)


def nonneg_sym(name):
    return sympy.Symbol(name, integer=True, nonnegative=True)


def make_plan(spatial=(), reduction=()):
    return CoordinatePlan(
        mode="identity",
        kernel_ranges=(
            tuple(sympy.sympify(value) for value in spatial),
            tuple(sympy.sympify(value) for value in reduction),
        ),
        node_maps=(),
        diagnostics=(),
        reuse_original_bodies=True,
    )


def make_cpp_wrapper():
    return object.__new__(DeferredNpuTritonCallWrapper)


def make_grouped_plan(
    *,
    buckets=(32,),
    group_id_count=2,
    grid_target=8,
    block_sub=32,
    representative_numel=None,
    max_grid=None,
):
    rule = [
        ("op", "ceildiv"),
        ("axis_name", "s0"),
        ("block_sub", block_sub),
    ]
    if representative_numel is not None:
        rule.append(("representative_numel", representative_numel))
    if max_grid is not None:
        rule.append(("max_grid", max_grid))
    return {
        "group_features": ({"buckets": buckets},),
        "group_id_count": group_id_count,
        "reachable_group_ids": (0,),
        "axis_arg_indices": {"s0": 0},
        "best_by_group": {"0": {"variant_id": "v0", "policy_id": "p0"}},
        "policies": {
            "p0": {
                "grid_target": grid_target,
                "static_blocks": (),
                "runtime_block_rules": (("rb0", tuple(rule)),),
            }
        },
    }


AXIS_X = nonneg_sym("x")


@pytest.mark.parametrize(
    "case_id,expr",
    [
        ("floordiv2", FloorDiv(AXIS_X, 2)),
        ("floordiv4", FloorDiv(AXIS_X, 4)),
        ("modular", ModularIndexing(AXIS_X, 1, 4)),
        ("modular_div2", ModularIndexing(AXIS_X, 2, 8)),
        ("max", sympy.Max(AXIS_X, 1)),
        ("min", sympy.Min(AXIS_X, 1)),
        ("pow", AXIS_X**2),
        ("sum_with_modular", AXIS_X + ModularIndexing(AXIS_X, 1, 4)),
        ("sum_with_floordiv", AXIS_X + FloorDiv(AXIS_X, 2)),
    ],
)
def test_cat01_r3_projected_or_nonlinear_term_must_not_be_low(case_id, expr):
    res = _low_axis_ids([expr], [("s:0", AXIS_X)])
    assert res == (), f"{case_id}: expected (), got {res}"


def test_cat02_r6_cpp_wrapper_must_not_drop_representative_runtime_block_branch():
    plan = make_grouped_plan(
        grid_target=8, block_sub=32, representative_numel=4096, max_grid=4
    )
    wrapper = make_cpp_wrapper()
    buf = IndentedBuffer()
    try:
        wrapper._generate_grouped_selection(buf, plan, ["a0"], ("v0",))
    except (RuntimeError, ValueError):
        return
    code = buf.getvalue()
    assert "4096" in code, f"representative_numel dropped in code:\n{code}"


def test_cat03_r4_zero_divisor_failure_is_catchable_by_planning_contract():
    axis_x = nonneg_sym("x")
    analyzer = NPUAxisAnalyzer(SizeVarAllocator())
    expr = FloorDiv(axis_x, sympy.Integer(0), evaluate=False)
    with pytest.raises(Exception) as exc_info:
        analyzer.analyze_expression(expr, {axis_x: sympy.Integer(8)})
    assert isinstance(exc_info.value, CONTRACT_ERRORS), (
        f"got {type(exc_info.value).__name__}: {exc_info.value}"
    )


def test_cat03_r4_zero_modulus_failure_is_catchable_by_planning_contract():
    axis_x = nonneg_sym("x")
    analyzer = NPUAxisAnalyzer(SizeVarAllocator())
    expr = ModularIndexing(axis_x, sympy.Integer(1), sympy.Integer(0))
    with pytest.raises(Exception) as exc_info:
        analyzer.analyze_expression(expr, {axis_x: sympy.Integer(8)})
    assert isinstance(exc_info.value, CONTRACT_ERRORS), (
        f"got {type(exc_info.value).__name__}: {exc_info.value}"
    )


def test_cat04_r5_bind_indirect_axes_must_not_silently_drop_unmatched_coordinate():
    axis_x, axis_y = nonneg_sym("x"), nonneg_sym("y")
    installed = nonneg_sym("i0")
    binding = IndirectBinding(
        site=(None, 0),
        target="tmp0",
        symbol=nonneg_sym("ind0"),
        size=ExpressionRewrite(sympy.Integer(8), sympy.Integer(8)),
        check=True,
        wrap_neg=True,
        source_index_names=frozenset({"y"}),
    )
    mapping = NodeCoordinateMap(
        node_name="n0",
        region_id=0,
        new_iter_vars=(axis_x, axis_y),
        new_reduce_vars=(),
        new_ranges=((sympy.Integer(8), sympy.Integer(8)), ()),
        old_indices=(axis_x, axis_y),
        indexing=(("y", ExpressionRewrite(axis_y, axis_y)),),
        indirect_bindings=(binding,),
        operations=(),
        access_index_names=frozenset({"y"}),
    )
    try:
        res = bind_indirect_axes(mapping, (axis_x,), (installed,))
    except ValueError:
        return
    assert res == {installed: frozenset({axis_y})}, f"got {res}"


def test_cat05_r6_cpp_wrapper_must_not_crash_on_absent_group_id_count():
    plan = make_grouped_plan(group_id_count=None)
    wrapper = make_cpp_wrapper()
    buf = IndentedBuffer()
    try:
        wrapper._generate_grouped_group_id(buf, plan)
    except (ValueError, RuntimeError):
        return
    assert buf.getvalue()


@pytest.mark.parametrize(
    "case_id,block",
    [("zero", 0), ("negative", -4), ("float", 2.5), ("string", "oops")],
)
def test_cat06_r3_build_execution_rejects_invalid_vector_block(case_id, block):
    roots = SplitTiling.build_roots(make_plan(spatial=(16,)), SizeVarAllocator())
    selection = _AxisSelection(
        axis_order=("s:0",),
        split_axes=(),
        vector_axes=("s:0",),
        whole_axes=(),
        grouped_secondary_roots=(),
    )
    with pytest.raises(CONTRACT_ERRORS):
        SplitTiling.build_execution(roots, selection, vector_blocks=(("s:0", block),))


@pytest.mark.parametrize(
    "case_id,block",
    [("zero", 0), ("negative", -2), ("float", 1.5), ("string", "oops")],
)
def test_cat06_r3_build_execution_rejects_invalid_program_block(case_id, block):
    roots = SplitTiling.build_roots(make_plan(spatial=(16,)), SizeVarAllocator())
    selection = _AxisSelection(
        axis_order=("s:0",),
        split_axes=("s:0",),
        vector_axes=(),
        whole_axes=(),
        grouped_secondary_roots=(),
    )
    with pytest.raises(CONTRACT_ERRORS):
        SplitTiling.build_execution(roots, selection, program_blocks=(("s:0", block),))


@pytest.mark.parametrize("grid_target", [0, -1, -8])
def test_cat07_r6_cpp_wrapper_must_reject_non_positive_grid_target(grid_target):
    plan = make_grouped_plan(grid_target=grid_target, block_sub=32)
    wrapper = make_cpp_wrapper()
    buf = IndentedBuffer()
    with pytest.raises((ValueError, RuntimeError)):
        wrapper._generate_grouped_selection(buf, plan, ["a0"], ("v0",))


@pytest.mark.parametrize("block_sub", [0, -1, -32])
def test_cat07_r6_cpp_wrapper_must_reject_non_positive_block_sub(block_sub):
    plan = make_grouped_plan(grid_target=8, block_sub=block_sub)
    wrapper = make_cpp_wrapper()
    buf = IndentedBuffer()
    with pytest.raises((ValueError, RuntimeError)):
        wrapper._generate_grouped_selection(buf, plan, ["a0"], ("v0",))


def test_cat08_r3_build_roots_rejects_spatial_axes_beyond_root_limits():
    with pytest.raises(CONTRACT_ERRORS):
        SplitTiling.build_roots(
            make_plan(spatial=(2, 3, 4, 5, 6, 7, 8)), SizeVarAllocator()
        )


def test_cat08_r3_build_roots_rejects_reduction_axes_beyond_root_limits():
    with pytest.raises(CONTRACT_ERRORS):
        SplitTiling.build_roots(
            make_plan(spatial=(8,), reduction=(4, 8, 16)), SizeVarAllocator()
        )


def test_cat09_r3_build_roots_rejects_negative_spatial_extent():
    with pytest.raises(CONTRACT_ERRORS):
        SplitTiling.build_roots(
            make_plan(spatial=(-4,), reduction=(4,)), SizeVarAllocator()
        )


@pytest.mark.parametrize("buckets", [(64, 32), (32, 32), (-4, 32), (0, -8)])
def test_cat10_r6_cpp_wrapper_must_reject_invalid_bucket_boundaries(buckets):
    plan = make_grouped_plan(buckets=buckets, group_id_count=len(buckets) + 1)
    wrapper = make_cpp_wrapper()
    buf = IndentedBuffer()
    with pytest.raises((ValueError, RuntimeError)):
        wrapper._generate_grouped_group_id(buf, plan)


def test_cat11_r5_unregistered_indirect_symbol_must_not_be_treated_as_affine():
    axis_x, idx = nonneg_sym("x"), nonneg_sym("idx")
    analyzer = NPUAxisAnalyzer(SizeVarAllocator())
    res = analyze_access_strides(idx * 2 + axis_x, (axis_x,), {}, analyzer)
    assert res[0][axis_x] is AxisStride.UNKNOWN and res[2] is not None, f"got {res}"


def test_cat11_r5_unregistered_indirect_symbol_must_not_allow_affine_ordering():
    axis_x, axis_y, idx = nonneg_sym("x"), nonneg_sym("y"), nonneg_sym("idx")
    analyzer = NPUAxisAnalyzer(SizeVarAllocator())
    res = analyze_access_strides(
        idx + 2 * axis_x + 4 * axis_y, (axis_x, axis_y), {}, analyzer
    )
    assert res[1] is False, f"got {res}"
