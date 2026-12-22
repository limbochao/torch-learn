# -*- coding: utf-8 -*-
"""DS-H 端到端探测（对应 TC-H-01 ~ TC-H-03）。

三类用例，定位各不相同：

- TC-H-01：unbacked 维 + 转置 + reshape(-1)，只编译 + 前向，**不写任何内部断言**，
  失败只可能来自 inductor / torch_npu 自身异常。
- TC-H-02：编译期崩溃探测。一组 reshape / permute / contiguous / expand 组合，
  分别在 backed 动态维与 unbacked 维上编译 + 前向，同样零内部断言，目标是撞出
  inductor 自己的编译期异常：
  * ir.py:677 `if length - 1 >= period - 1` —— 常数 coeff + 常数 divisor + 符号 length
    时关系式未求值，`bool()` 抛 TypeError；
  * ir.py:829-830 除数下界为 0 仍判可拆后继续走 split_expression，
    其中 statically_known_multiple_of（ir.py:1366）可能对 unbacked 符号求值
    -> GuardOnDataDependentSymNode。
- TC-H-03：数值一致性。编译结果与 eager 逐元素比对，暴露"误判可拆"造成的静默算错
  —— 这类问题不会抛异常，只能靠数值比对发现。多动态维那条受 NPU 8 维上限约束，
  只覆盖 s0..s7；符号名子串误判（ir.py:844-865，s1 与 s10）改由 L1 的 TC-G-03 覆盖。

TC-H-01 已实测 PASS：除数符号必然来自某个张量的维长，尺寸为 0 时张量为空、循环零迭代，
运行期不会真的除零；编译期 symbol_range_map 也不参与求值，所以这条缺陷在端到端
不会表现为 inductor 报错，证据以 test_ds_g_zero_lower_divisor.py 的红色用例为准。
"""
import pytest

from _ds_common import requires_npu_device

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.dynamic_shape_symbol, pytest.mark.ds_l3]


class _TransposeFlatten(torch.nn.Module):
    """转置后 reshape(-1)：非连续视图展开，索引需要按维长分解（出现符号除数/模数）。"""

    def forward(self, x):
        return x.t().reshape(-1) * 2.0


@requires_npu_device
def test_tc_h01_e2e_inductor_native_error(npu_device):
    """TC-H-01 端到端：只编译 + 前向，任何失败都来自 inductor 自身。

    两个维度各跑一遍（转置后内外维谁是除数取决于布局），每遍先跑非空 shape 触发编译，
    再让被标记的那一维取 0 跑一次。若 inductor 因为"除数可能为 0"而在编译期或运行期
    抛异常，本用例直接以 inductor 的原始异常失败。
    """
    from torch._dynamo.decorators import mark_unbacked

    for dim in (0, 1):
        torch._dynamo.reset()

        x = torch.randn(8, 16, device=npu_device)
        try:
            mark_unbacked(x, dim)
        except Exception as exc:  # pragma: no cover - 版本不支持时跳过
            pytest.skip(f"当前版本不支持 mark_unbacked: {exc!r}")

        compiled = torch.compile(_TransposeFlatten(), backend="inductor", dynamic=True)
        compiled(x)  # 编译期：inductor 若因除数可能为 0 报错，这里直接失败

        empty = (
            torch.randn(0, 16, device=npu_device)
            if dim == 0
            else torch.randn(8, 0, device=npu_device)
        )
        mark_unbacked(empty, dim)
        compiled(empty)  # 运行期：除数取 0


# ---------------------------------------------------------------- H-02 / H-03
# 每种写法都会让索引里出现以维长为除数/模数的 FloorDiv / ModularIndexing，
# 其中带常数因子的项（*4、*2）与常数除数组合会走到 ir.py:677 的未求值关系式分支。
_PATTERNS = {
    "reshape_split": lambda x: x.reshape(-1, 4) * 2.0,
    "permute_reshape": lambda x: x.permute(1, 0).reshape(-1, 4) * 2.0,
    "transpose_contiguous": lambda x: x.t().contiguous() * 2.0,
    "flatten_unsqueeze": lambda x: x.flatten(0, 1).unsqueeze(0) * 2.0,
    "expand_reshape": lambda x: x.unsqueeze(1).expand(-1, 4, -1).reshape(-1) * 2.0,
    "view_split_static": lambda x: x.reshape(-1, 2, 4).sum(dim=-1),
}


def _pattern_model(fn):
    class _Model(torch.nn.Module):
        def forward(self, x):
            return fn(x)

    return _Model()


def _mark_dim0(x, mode):
    """给第 0 维打标记：backed 动态维，或 unbacked（数据依赖，可能取 0）。"""
    try:
        if mode == "unbacked":
            from torch._dynamo.decorators import mark_unbacked

            mark_unbacked(x, 0)
        else:
            from torch._dynamo.decorators import mark_dynamic

            mark_dynamic(x, 0)
    except Exception as exc:  # pragma: no cover - 版本不支持时跳过
        pytest.skip(f"当前版本不支持 {mode} 标记: {exc!r}")
    return x


@requires_npu_device
@pytest.mark.parametrize("mode", ["backed", "unbacked"])
@pytest.mark.parametrize("name", sorted(_PATTERNS))
def test_tc_h02_compile_probe_no_internal_assert(name, mode, npu_device):
    """TC-H-02 编译期探测：只编译 + 前向，零内部断言。

    先用 (8, 16) 触发编译，再用 (6, 16) 复跑一次动态 shape 路径。任何失败都来自
    inductor / torch_npu 自身（TypeError、GuardOnDataDependentSymNode、ValueError 等）。
    """
    fn = _PATTERNS[name]
    torch._dynamo.reset()
    compiled = torch.compile(_pattern_model(fn), backend="inductor", dynamic=True)

    for shape in ((8, 16), (6, 16)):
        x = _mark_dim0(torch.randn(*shape, device=npu_device), mode)
        compiled(x)


@requires_npu_device
@pytest.mark.parametrize("name", sorted(_PATTERNS))
def test_tc_h03_compiled_matches_eager(name, npu_device):
    """TC-H-03 数值一致性：编译结果与 eager 逐元素比对，暴露错误拆分导致的静默算错。"""
    fn = _PATTERNS[name]
    torch._dynamo.reset()
    model = _pattern_model(fn)
    x = torch.randn(8, 16, device=npu_device)

    ref = model(x)
    out = torch.compile(model, backend="inductor", dynamic=True)(x)
    torch.testing.assert_close(out, ref)


@requires_npu_device
def test_tc_h03_many_dynamic_dims_matches_eager(npu_device):
    """TC-H-03 多动态维：8 个动态维同核（符号名 s0..s7），编译结果与 eager 逐元素比对。

    原构造用 11 维（s0..s10），目的是让 ir.py:844-865 的子串误判（s1 与 s10）进入同一
    个核；但 NPU 张量上限为 8 维，torch.randn(2,3,...,12) 直接被 aclnnInplaceNormal 拒绝
    （EZ1001: The self tensor cannot be larger than 8 dimensions），该构造无法执行。
    子串误判改由 L1 的 TC-G-03 直接打判定函数（test_ds_g_zero_lower_divisor.py），
    本条只保留"多动态维同核数值一致性"的端到端覆盖。
    """
    class _Model(torch.nn.Module):
        def forward(self, x):
            y = x.permute(*reversed(range(x.dim()))).contiguous()
            return y.reshape(-1) * 2.0

    torch._dynamo.reset()
    model = _Model()
    # 8 维（硬件上限），尺寸互不相同且都 >= 2，避免 0/1 特化与 duck shaping 复用同一符号
    x = torch.randn(2, 3, 4, 5, 6, 7, 8, 9, device=npu_device)

    ref = model(x)
    out = torch.compile(model, backend="inductor", dynamic=True)(x)
    torch.testing.assert_close(out, ref)
