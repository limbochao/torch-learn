# -*- coding: utf-8 -*-
"""动态 shape 符号用例：marker 注册与设备 fixture。"""
import pytest

MARKERS = (
    "dynamic_shape_symbol: 动态shape符号关键节点用例",
    "ds_l1: 函数级（打桩 V）",
    "ds_l2: 生成代码级",
    "ds_l3: 端到端数值/异常",
    "ds_baseline: 基线确认类（只记录实际行为）",
    "ds_defect: 缺陷类：断言正确行为，当前实现上预期 FAIL",
    "ai_generated: AI 生成用例",
)


def pytest_configure(config):
    for marker in MARKERS:
        config.addinivalue_line("markers", marker)


@pytest.fixture
def npu_device():
    import torch

    if not torch.npu.is_available():
        pytest.skip("需要可用的 NPU 设备")
    return torch.device("npu")
