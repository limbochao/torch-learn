"""运行原始集成归约用例的上游 CUDA Inductor 对照。"""

import pytest
import torch

from test_welford_norm_ori import RNUMEL_MAP, TEST_CASES, build_forward_and_inputs
from test_welford_norm_perf_cuda import perf_run, run_perf_compare


def check_integrated_outputs(tag, args, eager_output, compiled_output):
    torch.testing.assert_close(compiled_output, eager_output)


@pytest.mark.parametrize("case", TEST_CASES, ids=lambda case: case["name"])
def test_integrated_welford_cuda(perf_run, case):
    torch.manual_seed(0)
    name = case["name"]
    forward, args = build_forward_and_inputs(case, str(perf_run["device"]))
    run_perf_compare(
        perf_run, name, forward, args, RNUMEL_MAP[name],
        check=check_integrated_outputs, group_count_from_input=False,
    )
