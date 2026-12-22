# -*- coding: utf-8 -*-
"""DS-I 触发 torch_npu/inductor 自身报错（零断言用例）。

与 DS-C/DS-G 的区别：这里**不写断言、不捕获异常**，目的是让缺陷以 inductor 原生异常的
形式直接冒出来（TypeError / ValueError 等），而不是我们自己写的 assert 失败。

TC-I-01：真实 ShapeEnv 符号 + 真实实现函数。索引形态 FloorDiv(2*x0 + x1, 8)
         （静态内维：除数 8、系数 2；动态外维：轴长为符号）会走到
         ir.py:677 `if length - 1 >= period - 1`，length 是符号时该关系式无法求值，
         `if` 对它取 bool() → 期望看到 inductor 自己抛的 TypeError。
TC-I-02：同上，走 ModularIndexing 分支（探测性质，可能不触发）。
TC-I-03：端到端 torch.compile 探测（静态内维 + 动态外维的多种视图形态），不捕获异常。
"""
import pytest

sympy = pytest.importorskip("sympy")
torch = pytest.importorskip("torch")

from _ds_common import (  # noqa: E402
    FloorDiv,
    ModularIndexing,
    axis,
    make_graph,
    make_kernel,
    make_range_tree_nodes,
    npu_ir,
    patch_v,
    requires_ir,
)

pytestmark = [pytest.mark.dynamic_shape_symbol]


def _real_unbacked_symbols(count):
    """真实 ShapeEnv 的 unbacked（数据依赖）符号：integer=True，无正性假设。"""
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    env = ShapeEnv()
    return env, [env.create_unbacked_symint().node.expr for _ in range(count)]


@requires_ir
@pytest.mark.ds_l1
@pytest.mark.ds_defect
def test_tc_i01_integer_divisor_symbolic_length_raises():
    """TC-I-01 真实符号 + 整除数：不捕获异常，inductor 自身报错直接暴露。

    FloorDiv(2*x0 + x1, 8) 中，项 2*x0 的 coeff=2、divisor=8 都是整数，
    轴长 length 是符号 → calculate_max_remainder 走到 `length - 1 >= period - 1`
    （s0 - 1 >= 3）无法求值，`if` 取 bool() 抛 TypeError。
    """
    try:
        env, (s0, s1) = _real_unbacked_symbols(2)
    except (AttributeError, TypeError) as exc:
        pytest.skip(f"ShapeEnv.create_unbacked_symint 不可用: {exc!r}")

    x0, x1 = axis("x0"), axis("x1")
    nodes = make_range_tree_nodes({x0: s0, x1: s1})
    kernel = make_kernel(range_tree_nodes=nodes)

    with patch_v(kernel=kernel, graph=make_graph(env)):
        npu_ir.analyze_floordiv_expression(
            FloorDiv(2 * x0 + x1, sympy.Integer(8)), nodes
        )


@requires_ir
@pytest.mark.ds_l1
@pytest.mark.ds_defect
def test_tc_i02_integer_modulus_symbolic_length_raises():
    """TC-I-02 同构造走 ModularIndexing 分支（探测：不捕获异常，触发即为真实报错）。"""
    try:
        env, (s0, s1) = _real_unbacked_symbols(2)
    except (AttributeError, TypeError) as exc:
        pytest.skip(f"ShapeEnv.create_unbacked_symint 不可用: {exc!r}")

    x0, x1 = axis("x0"), axis("x1")
    nodes = make_range_tree_nodes({x0: s0, x1: s1})
    kernel = make_kernel(range_tree_nodes=nodes)

    expr = ModularIndexing(2 * x0 + x1, sympy.Integer(1), sympy.Integer(8))
    with patch_v(kernel=kernel, graph=make_graph(env)):
        npu_ir.analyze_modular_expression(expr, nodes)


# ------------------------------------------------------------------ 端到端探测
_E2E_PATTERNS = {
    # 静态内维 8 + 动态外维，触发以整数为除数/模数的索引线性化
    "reshape_static_inner": lambda x: x.reshape(-1, 8) * 2.0,
    # 同一 buffer 两种视图：典型会产生 FloorDiv / ModularIndexing 索引
    "two_views_same_buffer": lambda x: (x.reshape(-1, 8) * 2.0).reshape(-1)
    + x.reshape(-1),
    "flatten_view_of_2d": lambda x: x.reshape(-1).reshape(-1, 8).sum(dim=-1),
    "permute_then_reshape": lambda x: x.permute(1, 0).reshape(-1, 8) * 2.0,
}


def _pattern_model(name):
    fn = _E2E_PATTERNS[name]

    class _Model(torch.nn.Module):
        def forward(self, x):
            return fn(x)

    return _Model()


def _mark_dim0(x, mode):
    from torch._dynamo.decorators import mark_dynamic, mark_unbacked

    marker = mark_unbacked if mode == "unbacked" else mark_dynamic
    try:
        marker(x, 0)
    except Exception as exc:  # 标记接口不可用时跳过，不伪装成通过
        pytest.skip(f"{mode} 标记不可用: {exc!r}")


@pytest.mark.ds_l3
@pytest.mark.parametrize("mode", ["backed", "unbacked"])
@pytest.mark.parametrize("name", sorted(_E2E_PATTERNS))
def test_tc_i03_e2e_probe(name, mode, npu_device):
    """TC-I-03 端到端探测：不捕获异常，inductor 编译/运行期的任何报错都直接暴露。

    输入用 (8, 16) / (6, 16)：两个维度不相等，避免 permute 等形态把被标记的动态维
    钉成常数。若仍出现 ConstraintViolationError，说明该形态把标记维特化了，
    属用例构造问题而非产品缺陷，按 skip 处理并在信息里写明。
    """
    from torch.fx.experimental.symbolic_shapes import ConstraintViolationError

    torch._dynamo.reset()
    model = _pattern_model(name)

    x = torch.randn(8, 16, device=npu_device)
    _mark_dim0(x, mode)
    compiled = torch.compile(model, backend="inductor", dynamic=True)
    try:
        compiled(x)

        x2 = torch.randn(6, 16, device=npu_device)
        _mark_dim0(x2, mode)
        compiled(x2)
    except ConstraintViolationError as exc:
        pytest.skip(f"该形态把被标记的动态维特化为常数，属用例构造问题而非产品缺陷: {exc}")
