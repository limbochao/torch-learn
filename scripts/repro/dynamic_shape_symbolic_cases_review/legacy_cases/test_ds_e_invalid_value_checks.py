# -*- coding: utf-8 -*-
"""DS-E 非法值与边界（对应测试设计 TC-E-01 ~ TC-E-06）。

覆盖：
- ir.py transform_dims_in_indexing(1626) 的平台差异：非 A5 不可拆时抛 ValueError，
  A5 不可拆时降级为 SIMT_ONLY 后继续编译（已确认属设计意图）；
- ir.py split_expression(1335) 对符号 lower 的判定；
- ir.py should_skip_linearization_on_a5(1543) 的行为（当前无调用者）；
- fx_passes/utils/symbolic_shape_util.py statically_fits_int32(325) 的 int32 三值判定；
- cpp_wrapper_npu.py 分组 autotune 的生成期校验与运行期兜底代码。
"""
from types import SimpleNamespace

import pytest

from _ds_common import (
    FloorDiv,
    ModularIndexing,
    NPUKernelType,
    _unevaluated,
    axis,
    call_or_skip,
    make_kernel,
    make_range_tree_nodes,
    npu_ir,
    patch_v,
    plain_sym,
    requires_ir,
)

sympy = pytest.importorskip("sympy")

pytestmark = [pytest.mark.dynamic_shape_symbol, pytest.mark.ds_l1]


def _fake_self():
    return SimpleNamespace(
        indexing={"0": axis("x0")}, indexing_exprs={}, var_ranges={}
    )


def _patch_linearization(monkeypatch, can_split_all):
    monkeypatch.setattr(npu_ir, "build_symbolvar_data", lambda indexing: ({}, {}, {}))
    monkeypatch.setattr(npu_ir, "simplify_index_max_and_mod", lambda expr: expr)
    monkeypatch.setattr(
        npu_ir, "analyze_expression", lambda expr, nodes: {"can_split_all": can_split_all}
    )


@requires_ir
def test_tc_e01_non_a5_raises_on_unsplittable(monkeypatch):
    """TC-E-01 非 A5：不可拆时抛 ValueError（ir.py:1662）。"""
    monkeypatch.setattr(npu_ir, "is_ascend950", False)
    _patch_linearization(monkeypatch, can_split_all=False)

    with patch_v(kernel=make_kernel(range_tree_nodes={})):
        with pytest.raises(ValueError):
            npu_ir.transform_dims_in_indexing(_fake_self(), [])


@requires_ir
@pytest.mark.ds_baseline
def test_tc_e02_a5_downgrades_to_simt_only(monkeypatch):
    """TC-E-02 基线（已确认设计意图）：A5 不可拆时只写 warning、置 SIMT_ONLY 后返回，不抛异常（ir.py:1648-1660）。"""
    monkeypatch.setattr(npu_ir, "is_ascend950", True)
    _patch_linearization(monkeypatch, can_split_all=False)
    kernel = make_kernel(range_tree_nodes={})

    with patch_v(kernel=kernel):
        npu_ir.transform_dims_in_indexing(_fake_self(), [])

    assert kernel.npu_kernel_type == NPUKernelType.SIMT_ONLY, (
        "A5 不可拆时应降级为 SIMT_ONLY，实际 npu_kernel_type={!r}".format(
            getattr(kernel, "npu_kernel_type", None)
        )
    )


@requires_ir
def test_tc_e03_group_autotune_switch_defaults():
    """TC-E-03 分组 autotune 开关默认值（config.py:396-408/448-453）。

    三个开关都由环境变量驱动；仅在对应环境变量未设置时断言默认值，
    环境变量已设置时跳过，避免把显式配置误判成默认值变更。
    """
    import os

    from torch_npu._inductor import config as npu_config

    expected = {
        "enable_symbolic_shape_group_autotune": (
            "INDUCTOR_ASCEND_SYMBOLIC_GROUP_AUTOTUNE",
            False,
        ),
        "symbolic_group_allow_templates": (
            "INDUCTOR_ASCEND_SYMBOLIC_GROUP_TEMPLATES",
            ("pointwise", "reduction", "persistent_reduction"),
        ),
        "symbolic_group_max_benchmark_memory_ratio": (
            "INDUCTOR_ASCEND_SYMBOLIC_GROUP_MAX_BENCHMARK_MEMORY_RATIO",
            0.25,
        ),
    }

    missing = [name for name in expected if not hasattr(npu_config, name)]
    assert not missing, f"config 缺少分组 autotune 开关: {missing}"

    for name, (env_name, default) in expected.items():
        actual = getattr(npu_config, name)
        if env_name in os.environ:
            pytest.skip(f"{env_name} 已设置（{name}={actual!r}），跳过默认值断言")
        assert actual == default, f"{name} 默认值应为 {default!r}，实际 {actual!r}"


def _symbolic_shape_util():
    """延迟导入 symbolic_shape_util（fx_passes 依赖较重，导入失败时跳过）。"""
    try:
        from torch_npu._inductor.fx_passes.utils import symbolic_shape_util
    except Exception as exc:  # pragma: no cover - 环境缺依赖时跳过
        pytest.skip(f"symbolic_shape_util 不可用: {exc!r}")
    return symbolic_shape_util


def _symint_with_range(lo, hi, name="s0", hint=None):
    """值域为 [lo, hi] 的 SymInt：只写 ShapeEnv.var_to_range，不分配张量、不加 guard。

    hint 只落在 node._hint 上，不参与静态求值，用于验证判定不依赖 hint。
    """
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from torch.utils._sympy.value_ranges import ValueRanges

    env = ShapeEnv()
    sym = sympy.Symbol(name, integer=True)
    env.var_to_range[sym] = ValueRanges(lo, hi)
    if hint is None:
        hint = (lo + hi) // 2
    return call_or_skip(env.create_symintnode, sym, hint=hint)


def _unbacked_symint():
    """无 hint、无值域约束的 unbacked SymInt（.item() 符号）。"""
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    return call_or_skip(ShapeEnv().create_unbacked_symint)


@requires_ir
@pytest.mark.ds_baseline
@pytest.mark.parametrize(
    "vals, expected",
    [
        ((0,), True),
        ((2147483647,), True),
        ((-2147483648,), True),
        ((2147483648,), False),
        ((-2147483649,), False),
        ((True,), False),
        ((False,), False),
        ((), False),
        ((1.5,), False),
        ((None,), False),
        ((sympy.Integer(8),), False),
        ((8, 2147483648), False),
        ((8, 9, 10), True),
    ],
)
def test_tc_e04_static_int32_boundary(vals, expected):
    """TC-E-04 静态值：int32 边界内外、bool/空参/非 int 类型
    （symbolic_shape_util.py:325-347）。"""
    ssu = _symbolic_shape_util()

    assert ssu.statically_fits_int32(*vals) is expected


@requires_ir
@pytest.mark.ds_baseline
def test_tc_e04_symbolic_range_is_conservative():
    """TC-E-04 符号值：只有值域可证落在 int32 内才判 True，不可用 hint 代替值域
    （symbolic_shape_util.py:339-344；torch statically_known_true 只读 var_to_range）。"""
    ssu = _symbolic_shape_util()

    in_range = _symint_with_range(0, 1024)
    full_range = _symint_with_range(-(2 ** 31), 2 ** 31 - 1)
    over_max = _symint_with_range(0, 2 ** 31)
    below_min = _symint_with_range(-(2 ** 31) - 1, 0)
    wide_range_small_hint = _symint_with_range(0, 2 ** 40, hint=8)
    unbacked = _unbacked_symint()

    assert ssu.statically_fits_int32(in_range) is True
    assert ssu.statically_fits_int32(full_range) is True
    assert ssu.statically_fits_int32(over_max) is False
    assert ssu.statically_fits_int32(below_min) is False
    assert ssu.statically_fits_int32(wide_range_small_hint) is False
    assert ssu.statically_fits_int32(unbacked) is False
    assert ssu.statically_fits_int32(in_range, over_max) is False
    assert ssu.statically_fits_int32(in_range, 8) is True


@requires_ir
@pytest.mark.ds_baseline
def test_tc_e04_switch_off_degrades_to_static(monkeypatch):
    """TC-E-04 开关关闭：NPU_INDUCTOR_DYNAMIC_FX_PASS=0 时符号值一律判不可证，
    静态值判定不受影响（symbolic_shape_util.py:36-45/60-63）。"""
    ssu = _symbolic_shape_util()
    sym = _symint_with_range(0, 1024)

    monkeypatch.setenv("NPU_INDUCTOR_DYNAMIC_FX_PASS", "0")
    assert ssu.dynamic_fx_pass_enabled() is False
    assert ssu.statically_fits_int32(sym) is False
    assert ssu.statically_fits_int32(8) is True

    monkeypatch.setenv("NPU_INDUCTOR_DYNAMIC_FX_PASS", "1")
    assert ssu.dynamic_fx_pass_enabled() is True
    assert ssu.statically_fits_int32(sym) is True


@requires_ir
@pytest.mark.ds_defect
def test_tc_e05_symbolic_lower_should_not_raise_typeerror():
    """TC-E-05 缺陷：split_expression 用下标访问 lower["free_symbols"]（ir.py:1390-1396），
    lower 为非 Symbol 但含自由符号的表达式（如 2*s0）时抛 TypeError，应为 lower.free_symbols。"""
    x0, x1 = axis("x0"), axis("x1")
    s0, s1 = plain_sym("s0"), plain_sym("s1")
    expr = _unevaluated(ModularIndexing, x0 + x1, 2 * s0, s1)

    with patch_v(kernel=make_kernel(range_tree_nodes=make_range_tree_nodes({x0: s0, x1: s0}))):
        npu_ir.split_expression(expr)  # 不捕获异常：实现崩溃即缺陷


@requires_ir
@pytest.mark.ds_baseline
def test_tc_e05_skip_linearization_helper_behavior(monkeypatch):
    """TC-E-05 基线：should_skip_linearization_on_a5（ir.py:1543-1571）行为符合文档。

    注意：该函数与其辅助 has_dynamic_shape 在 torch_npu 全仓无调用者（死代码），
    A5 实际只在 transform_dims_in_indexing 的 can_split_all=False 时降级。
    """
    x0 = axis("x0")
    s0 = plain_sym("s0")

    monkeypatch.setattr(npu_ir, "is_ascend950", False)
    assert npu_ir.should_skip_linearization_on_a5({"x0": s0}, {"0": x0}) is False

    monkeypatch.setattr(npu_ir, "is_ascend950", True)
    assert npu_ir.should_skip_linearization_on_a5({"x0": s0}, {}) is True
    assert npu_ir.should_skip_linearization_on_a5({"x0": sympy.Integer(8)}, {}) is False
    assert npu_ir.should_skip_linearization_on_a5({}, {"0": FloorDiv(x0, s0)}) is True
    assert npu_ir.should_skip_linearization_on_a5({}, {"0": FloorDiv(x0, sympy.Integer(8))}) is False


def _cpp_wrapper_cls():
    """延迟导入 cpp_wrapper_npu（依赖较重，导入失败时跳过）。"""
    try:
        from torch_npu._inductor.codegen.cpp_wrapper_npu import (
            DeferredNpuTritonCallWrapper,
        )
    except Exception as exc:  # pragma: no cover - 环境缺依赖时跳过
        pytest.skip(f"cpp_wrapper_npu 不可用: {exc!r}")
    return DeferredNpuTritonCallWrapper


def _cpp_wrapper_instance():
    """只验证生成期校验逻辑：跳过 dataclass __init__，避免构造完整 wrapper。"""
    cls = _cpp_wrapper_cls()
    return cls.__new__(cls)


def _prefix():
    from torch._inductor.utils import IndentedBuffer

    return IndentedBuffer()


def _runtime_block_plan(representative=False):
    """单个可达 group、单个运行期 block 规则的最简 plan。"""
    rule = [("op", "ceildiv"), ("axis_name", "x0"), ("block_sub", 128)]
    if representative:
        rule.extend((("representative_numel", 1024), ("max_grid", 64)))
    return {
        "runtime_block_append_order": ("rb0",),
        "axis_arg_indices": {"x0": 0},
        "best_by_group": {"0": {"variant_id": "v0", "policy_id": "p0"}},
        "reachable_group_ids": (0,),
        "policies": {
            "p0": {
                "static_blocks": (),
                "runtime_block_rules": (("rb0", tuple(rule)),),
                "grid_target": 8,
            }
        },
    }


@requires_ir
def test_tc_e06_grouped_active_variants_guards():
    """TC-E-06 生成期校验：best_by_group 为空或无可用 variant 时必须显式失败（cpp_wrapper_npu.py:157-177）。"""
    cls = _cpp_wrapper_cls()

    with pytest.raises(RuntimeError, match="best_by_group"):
        cls._grouped_active_variants({})

    with pytest.raises(RuntimeError, match="no active compiled variants"):
        cls._grouped_active_variants(
            {
                "best_by_group": {"0": {"variant_id": "v1", "policy_id": "p0"}},
                "variant_order": ("v0",),
            }
        )

    assert (
        cls._grouped_active_variants(
            {
                "best_by_group": {"0": {"variant_id": "v1", "policy_id": "p0"}},
                "variant_order": ("v0", "v1"),
            }
        )
        == ("v1",)
    )


@requires_ir
def test_tc_e06_grouped_load_meta_requires_meta():
    """TC-E-06 生成期校验：variant 缺 load_meta 时必须显式失败（cpp_wrapper_npu.py:179-190）。"""
    cls = _cpp_wrapper_cls()

    with pytest.raises(RuntimeError, match="load_meta"):
        cls._grouped_load_meta({"variants": {"v0": {}}}, "v0")

    meta = {"cubin_path": "/tmp/v0.cubin"}
    assert cls._grouped_load_meta({"variants": {"v0": {"load_meta": meta}}}, "v0") == meta


@requires_ir
def test_tc_e06_feature_inputs_guards():
    """TC-E-06 生成期校验：feature 输入与来源数量不一致、未知来源多轴时必须显式失败（cpp_wrapper_npu.py:192-221）。"""
    wrapper = _cpp_wrapper_instance()
    prefix = _prefix()

    with pytest.raises(RuntimeError, match="do not match"):
        wrapper._generate_grouped_feature_inputs(
            prefix, {"feature_arg_indices": ((0,),), "feature_sources": ()}, ["a0", "a1"]
        )

    with pytest.raises(RuntimeError, match="expects one axis"):
        wrapper._generate_grouped_feature_inputs(
            prefix,
            {"feature_arg_indices": ((0, 1),), "feature_sources": ({"source": "unknown"},)},
            ["a0", "a1"],
        )

    wrapper._generate_grouped_feature_inputs(
        prefix,
        {"feature_arg_indices": ((0, 1),), "feature_sources": ({"source": "outer_product"},)},
        ["a0", "a1"],
    )
    assert "int64_t grouped_feature_0 = a0 * a1;" in prefix.getvalue()


@requires_ir
def test_tc_e06_runtime_guards_are_generated():
    """TC-E-06 运行期兜底：group id 越界、命中未覆盖 group 必须抛异常；缺 winner 必须显式失败
    （cpp_wrapper_npu.py:223-256/296-302/353-358）。"""
    wrapper = _cpp_wrapper_instance()

    prefix = _prefix()
    wrapper._generate_grouped_group_id(
        prefix, {"group_features": ({"buckets": (8,)},), "group_id_count": 3}
    )
    group_id_code = prefix.getvalue()
    assert "grouped_group_id >= 3" in group_id_code
    assert "group id out of range" in group_id_code

    prefix = _prefix()
    with pytest.raises(RuntimeError, match="missing winner"):
        wrapper._generate_grouped_selection(
            prefix, {"best_by_group": {}, "reachable_group_ids": (0,)}, ["a0"], ("v0",)
        )

    prefix = _prefix()
    wrapper._generate_grouped_selection(prefix, _runtime_block_plan(), ["a0"], ("v0",))
    selection_code = prefix.getvalue()
    assert "if (axis_numel <= 0) return 1;" in selection_code
    assert "an unavailable group" in selection_code


@requires_ir
@pytest.mark.ds_defect
def test_tc_e06_runtime_block_call_drops_representative_and_max_grid():
    """TC-E-06 缺陷：cpp wrapper 生成 resolve_grouped_runtime_block 调用时只传 3 个实参
    （cpp_wrapper_npu.py:334-339），丢弃 rule 中的 representative_numel / max_grid；
    Python 侧 resolve_grouped_runtime_block（triton_heuristics.py:4029-4066）在
    axis_numel < representative_numel 时走 max_grid 分支，两条路径算出的 block 不同。"""
    from torch_npu._inductor.runtime.triton_heuristics import (
        resolve_grouped_runtime_block,
    )

    wrapper = _cpp_wrapper_instance()
    prefix = _prefix()
    wrapper._generate_grouped_selection(
        prefix, _runtime_block_plan(representative=True), ["a0"], ("v0",)
    )
    code = prefix.getvalue()

    call_lines = [
        line for line in code.splitlines() if "rb0 = resolve_grouped_runtime_block(" in line
    ]
    assert call_lines, f"未生成 runtime block 解析调用:\n{code}"

    python_value = resolve_grouped_runtime_block(64, 8, 128, 1024, 64)
    cpp_like_value = resolve_grouped_runtime_block(64, 8, 128)

    assert "1024" in call_lines[0] and "64" in call_lines[0], (
        "生成的 C++ 调用未携带 representative_numel/max_grid（cpp_wrapper_npu.py:334-339 只传 "
        f"axis/grid_target/block_sub）: {call_lines[0].strip()}；axis_numel=64 时 Python 侧算得 "
        f"block={python_value}，cpp wrapper 路径算得 block={cpp_like_value}，同一 shape 两条路径不一致"
    )


@requires_ir
@pytest.mark.ds_defect
def test_tc_e06_runtime_block_lambda_lacks_positivity_guard():
    """TC-E-06 缺陷：生成的 C++ lambda 只兜底 axis_numel <= 0（cpp_wrapper_npu.py:274-291），
    未校验 expected_grid / block_sub；Python 侧对二者 <= 0 显式抛 ValueError
    （triton_heuristics.py:4039-4042），C++ 侧会整数除零。

    上游当前用 max(1, ...) / > 0 校验保证取值为正，属健壮性缺口与双实现不一致。
    """
    wrapper = _cpp_wrapper_instance()
    prefix = _prefix()
    wrapper._generate_grouped_selection(prefix, _runtime_block_plan(), ["a0"], ("v0",))
    code = prefix.getvalue()

    assert "expected_grid <= 0" in code and "block_sub <= 0" in code, (
        "生成的 C++ lambda 未校验 expected_grid / block_sub 为正（Python 侧 "
        "triton_heuristics.py:4039-4042 显式 raise ValueError），运行期会整数除零"
    )
