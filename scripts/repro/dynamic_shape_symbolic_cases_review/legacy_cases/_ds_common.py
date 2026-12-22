# -*- coding: utf-8 -*-
"""动态 shape 符号用例公共工具。

对应《动态shape符号测试设计.md》的 L1（函数级）测试：直接调用
``torch_npu._inductor.codegen.ir`` 内部函数，并用桩替换模块级 ``V``。
"""
import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest

try:
    import sympy
except Exception:  # pragma: no cover - 环境缺 sympy 时全部跳过
    sympy = None

torch = None
npu_ir = None
FloorDiv = ModularIndexing = None
Max = Min = PythonMod = None
IntInfinity = ValueRanges = ValueRangeError = bound_sympy = None
NPUKernelType = None
HAS_NPU_IR = False
_IMPORT_ERROR = None

try:
    import torch  # noqa: F401
    import torch_npu  # noqa: F401
    from torch._inductor.ir import FloorDiv, ModularIndexing
    from torch.utils._sympy.functions import Max, Min, PythonMod
    from torch.utils._sympy.value_ranges import (
        IntInfinity,
        ValueRangeError,
        ValueRanges,
        bound_sympy,
    )
    from torch_npu._inductor.codegen import ir as npu_ir
    from torch_npu._inductor.codegen.triton_utils import NPUKernelType

    HAS_NPU_IR = True
except Exception as exc:  # pragma: no cover - 环境缺依赖时整体跳过
    _IMPORT_ERROR = exc


def _npu_available():
    if not HAS_NPU_IR:
        return False
    try:
        return bool(torch.npu.is_available())
    except Exception:
        return False


requires_ir = pytest.mark.skipif(
    not HAS_NPU_IR, reason=f"torch_npu._inductor.codegen.ir 不可用: {_IMPORT_ERROR}"
)
requires_npu_device = pytest.mark.skipif(not _npu_available(), reason="需要可用的 NPU 设备")


# --------------------------------------------------------------------------
# 符号与桩
# --------------------------------------------------------------------------
def sym(name):
    """backed size 符号：torch 以 positive=True 创建（symbolic_shapes.py:5024、5127-5133，
    并额外断言 s > 1）。sympy 可据此在构造期折叠 Max(s0, 0) / Max(s0, 1) / Min(s0, 1)。"""
    return sympy.Symbol(name, integer=True, positive=True)


def size_sym(name):
    """非负整数符号（合成，torch 并不这样建符号）：用于演示"带非负假设时 Max(s0, 0)
    仍被 sympy 折叠、Max(s0, 1) 保留"。"""
    return sympy.Symbol(name, integer=True, nonnegative=True)


def plain_sym(name):
    """unbacked 符号：torch 只带 integer=True（symbolic_shapes.py:4933-4937），与任何
    常数都不可比较，Max/Min 一定保留 —— DTS2612030004167（.item() 符号）的真实触发路径。"""
    return sympy.Symbol(name, integer=True)


def axis(name):
    """轴变量：非负整数。"""
    return sympy.Symbol(name, integer=True, nonnegative=True)


def bare(name):
    """无任何假设的符号，用于触发 sympy 关系式无法求值。"""
    return sympy.Symbol(name)


class MockRangeNode:
    def __init__(self, length):
        self.length = length


def make_range_tree_nodes(mapping):
    """mapping: {轴符号: length}"""
    return {k: MockRangeNode(v) for k, v in mapping.items()}


def range_entry(lower, upper=None):
    """模拟 V.kernel.symbol_range_map 中的一项。

    修复后的 simplify_index_max_and_mod 同时读 .lower 与 .upper（ir.py:1691/1694），
    真实条目来自 shape_env.var_to_range（ValueRanges），无上界时 upper 为 IntInfinity。
    """
    if upper is None:
        upper = IntInfinity() if IntInfinity is not None else sympy.oo
    return SimpleNamespace(lower=lower, upper=upper)


def make_kernel(symbol_range_map=None, range_tree_nodes=None, range_tree_nodes_removed=None):
    return SimpleNamespace(
        symbol_range_map=symbol_range_map or {},
        range_tree_nodes=range_tree_nodes if range_tree_nodes is not None else {},
        range_tree_nodes_removed=range_tree_nodes_removed or {},
    )


@contextlib.contextmanager
def patch_v(kernel=None, graph=None):
    """替换 ir 模块级 V（实现通过 V.kernel / V.graph 访问）。"""
    stub = SimpleNamespace(kernel=kernel, graph=graph)
    with patch.object(npu_ir, "V", stub):
        yield stub


def make_graph(shape_env):
    return SimpleNamespace(sizevars=SimpleNamespace(shape_env=shape_env))


def make_shape_env(var_to_range=None):
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    env = ShapeEnv()
    if var_to_range:
        env.var_to_range.update(var_to_range)
    return env


def call_or_skip(fn, *args, **kwargs):
    """依赖上游内部接口的调用：签名不兼容时跳过而不是失败。"""
    try:
        return fn(*args, **kwargs)
    except (TypeError, AttributeError, NotImplementedError) as exc:
        pytest.skip(f"依赖上游内部接口，当前版本签名不兼容: {exc!r}")


def _unevaluated(cls, *args):
    """构造未化简的函数实例。

    torch 的 Max/Min 走 MinMaxBase.__new__（torch/utils/_sympy/functions.py:615-658），
    构造期就按符号假设折叠；该 __new__ 会 pop 掉 ``evaluate`` 关键字，因此第二级
    ``cls(*args, evaluate=False)`` 在 torch 2.10 可用，第三级兜底老版本。
    三级都拿不到未化简形式时 skip（不伪装成通过）。
    """
    expr = cls(*args)
    if isinstance(expr, cls) and len(expr.args) == len(args):
        return expr
    try:
        expr = cls(*args, evaluate=False)
        if isinstance(expr, cls) and len(expr.args) == len(args):
            return expr
    except TypeError:
        pass
    expr = sympy.Basic.__new__(cls, *args)
    if isinstance(expr, cls) and len(expr.args) == len(args):
        return expr
    pytest.skip(f"{cls.__name__}{args} 无法构造未化简形式（sympy 化简为 {cls(*args)}）")


def max2(a, b):
    """两参数 Max（未化简）。"""
    return _unevaluated(Max, a, b)


def maxn(*args):
    """多参数 Max（未化简），用于触发实现的两参数解包。"""
    return _unevaluated(Max, *args)


def min2(a, b):
    """两参数 Min（未化简）。"""
    return _unevaluated(Min, a, b)


class FakeSizevars:
    """_floor_div_terms_do_not_carry 用的 sizevars 桩。"""

    def __init__(self, var_to_range=None, gt=True, lt=None, lt_raises=None):
        self.shape_env = SimpleNamespace(var_to_range=var_to_range or {})
        self._gt = gt
        self._lt = lt
        self._lt_raises = lt_raises

    def statically_known_gt(self, a, b):
        return self._gt

    def statically_known_lt(self, a, b):
        if self._lt_raises is not None:
            raise self._lt_raises
        if self._lt is not None:
            return self._lt
        return bool(sympy.Integer(int(a)) < sympy.Integer(int(b)))


# --------------------------------------------------------------------------
# L3 端到端辅助
# --------------------------------------------------------------------------
def make_transposed_model():
    """动态 shape + 转置视图 + 逐元素 + 归约，覆盖索引线性化路径。"""
    import torch

    class _Model(torch.nn.Module):
        def forward(self, x):
            t = x.t()
            return (t * 2.0 + 1.0).sum(dim=1)

    return _Model()


def compile_and_run(model, *inputs, dynamic=True):
    """返回 (结果, 生成代码列表)。"""
    from torch._inductor.utils import run_and_get_code

    compiled = torch.compile(model, backend="inductor", dynamic=dynamic)
    return run_and_get_code(compiled, *inputs)
