# -*- coding: utf-8 -*-
"""DS-B / DS-D 端到端（L3）：极值 shape、hint 范围、grouped autotune 开关、多动态维。

对应测试设计 TC-B-04、TC-D-07 ~ TC-D-14 的可执行部分；
依赖 split_tiling / symbolic_grouping 内部细节的用例标注为待复核。
"""
import pytest

from _ds_common import compile_and_run, make_transposed_model, requires_npu_device

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.dynamic_shape_symbol, pytest.mark.ds_l3, requires_npu_device]


@pytest.mark.parametrize("shape", [(0, 8), (1, 8), (2, 8), (8, 4096)])
def test_ds_b_extreme_shapes_match_eager(shape, npu_device):
    """极值 shape（0/1/最大值）编译结果与 eager 一致。"""
    model = make_transposed_model()
    x = torch.randn(*shape, device=npu_device)

    out, _ = compile_and_run(model, x, dynamic=True)

    torch.testing.assert_close(out, model(x), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("size", [1, 2, 4096])
def test_ds_b04_hint_range_mark_dynamic(size, npu_device):
    """TC-B-04 hint 兜底：第 1 维声明动态范围 [1, 4096] 后各尺寸结果正确。

    size=1 不能用 mark_dynamic：dynamo 对 0/1 维一律特化为常数，显式强标记会触发
    ConstraintViolationError（"You marked L['x'].size()[1] as dynamic but your code
    specialized it to be a constant (1)"），属用例构造问题而非产品缺陷。故 size=1 用
    maybe_mark_dynamic（弱标记，被特化也不报错）；其余尺寸仍用 mark_dynamic 传 min/max
    保留 hint 兜底语义。
    """
    model = make_transposed_model()
    x = torch.randn(8, size, device=npu_device)
    torch._dynamo.mark_dynamic(x, 0)
    if size == 1:
        torch._dynamo.maybe_mark_dynamic(x, 1)
    else:
        torch._dynamo.mark_dynamic(x, 1, min=1, max=4096)

    out, _ = compile_and_run(model, x, dynamic=True)

    torch.testing.assert_close(out, model(x), rtol=2e-2, atol=2e-2)


def _set_group_autotune(monkeypatch, value):
    from torch_npu._inductor import config as npu_config

    name = "inductor_ascend_symbolic_group_autotune"
    if not hasattr(npu_config, name):
        pytest.skip(f"config 缺少 {name}，属性名待复核")
    monkeypatch.setattr(npu_config, name, value)


@pytest.mark.parametrize("switch", [0, 1])
def test_ds_d07_grouped_autotune_switch(switch, npu_device, monkeypatch):
    """TC-D-07 ~ TC-D-12：grouped autotune 开/关下结果均正确，且能拿到生成代码。"""
    _set_group_autotune(monkeypatch, switch)
    model = make_transposed_model()

    for shape in [(8, 16), (16, 32)]:
        x = torch.randn(*shape, device=npu_device)
        out, codes = compile_and_run(model, x, dynamic=True)
        assert codes, "未获取到生成代码"
        torch.testing.assert_close(out, model(x), rtol=2e-2, atol=2e-2)


def test_ds_d06_three_dynamic_dims_end_to_end(npu_device):
    """TC-D-06 端到端代理：三个动态维 + permute 视图，结果与 eager 一致。"""

    class _Model(torch.nn.Module):
        def forward(self, x):
            return (x.permute(2, 0, 1) * 3.0).sum(dim=2)

    model = _Model()
    for shape in [(2, 3, 4), (5, 1, 7)]:
        x = torch.randn(*shape, device=npu_device)
        out, _ = compile_and_run(model, x, dynamic=True)
        torch.testing.assert_close(out, model(x), rtol=2e-2, atol=2e-2)


def test_ds_d13_cpp_wrapper_group_id_pending():
    """TC-D-13/TC-D-14：cpp_wrapper 侧 group id 传递与两侧一致性待复核后补齐。"""
    pytest.skip("需复核 cpp_wrapper_npu.py:203-290/416 的 group id 传递逻辑")
