"""Run the original Welford performance tests on CUDA."""

# Reuse the NPU test functions and initialize their environment before importing torch.
from test_welford_norm_ori import *  # noqa: F401, F403

import pytest
import torch


@pytest.fixture(scope="module")
def norm_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        pytest.fail("CUDA profiler is unavailable")
    torch.cuda.set_device(0)
    return "cuda:0"
