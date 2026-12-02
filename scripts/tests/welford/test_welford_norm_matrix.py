# ============================================================
# Inductor Welford 归约特性测试用例
# 【AI生成标识】
#   生成工具: Trae Agent
#   生成版本: V1.0
#   生成日期: 2026-11-21
#   测试设计来源: welford_test_design.xmind
#   用例覆盖:
#     分支2 Norm类算子精度矩阵:
#       TC_ENV_001  NPU Welford 配置检查
#       TC_RMS_001~004  RMSNorm 前向/融合/反向/数值稳定性
#       TC_BN_001~003   BatchNorm 前向/融合/反向
#       TC_GN_001~003   GroupNorm 前向/融合/反向
#       TC_IN_001~004   InstanceNorm 前向/融合/反向/数值稳定性
#     分支3 SIMD规约代码生成:
#       TC_SIMD_001  小规约精度验证 (rnumel < 4096)
#       TC_SIMD_002  大规约精度验证 (rnumel > 4096)
#     分支4 全归约用例:
#       TC_FULL_001  r轴为全量规约轴, x轴等于1 (整张量规约出标量)
#     分支5 尾块有效计数与静态数值稳定:
#       TC_TAIL_001  norm类大数吃小数 (非整除尾块 + 大均值)
# 分支6 LayerNorm-family case 精度补充 (用例定义已内置, 不依赖 norm.py 文件):
#       TC_LN_INT_001  全部 65 个 case 参数化 (Inductor 与 eager 对拍)
#   适用平台: Ascend NPU (A5)、CUDA GPU
#   对应PR: https://gitcode.com/Ascend/pytorch/pull/49828
#   WELFORD_TEST_DEVICE=auto|cuda|npu，默认优先使用可用的 CUDA。
#   NPU 开启 Welford，CUDA 由 Inductor 选择归约策略。
#   存量参考: inductor_layernorm_cases/test_layernorm_welford.py
#     (LayerNorm 精度矩阵由存量用例 TC_LN_001~012 覆盖, 此处不重复设计)
# ============================================================

import os
import sys

import pytest
import torch
from torch import empty_strided
from torch._dynamo.testing import rand_strided

# ============================================================
# 测试配置
# ============================================================

# dtype 与容差 (来自脑图公共参数维度)
DTYPE_CONFIG = {
    torch.float32: {"rtol": 1e-5, "atol": 1e-5},
    torch.float16: {"rtol": 1e-3, "atol": 1e-3},
    torch.bfloat16: {"rtol": 1e-2, "atol": 1e-2},
}
SUPPORTED_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
EPSILON = 1e-6


@pytest.fixture(scope="module")
def norm_device():
    backend = os.getenv("WELFORD_TEST_DEVICE", "auto")
    if backend not in ("auto", "cuda", "npu"):
        pytest.fail(f"WELFORD_TEST_DEVICE must be auto, cuda or npu, got {backend!r}")

    if backend != "npu" and torch.cuda.is_available():
        yield torch.device("cuda", torch.cuda.current_device())
        return
    if backend == "cuda":
        pytest.skip("CUDA is not available")

    try:
        import torch_npu  # noqa: F401  # registers torch.npu
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
        reason = (
            "CUDA is not available and torch_npu is not installed"
            if backend == "auto" else "torch_npu is not installed"
        )
        pytest.skip(reason)
    if not torch.npu.is_available():
        pytest.skip("CUDA and NPU are not available" if backend == "auto" else "NPU is not available")

    from torch_npu._inductor import config as npu_config

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TORCHINDUCTOR_ENABLE_WELFORD", "1")
        patch.setattr(npu_config, "enable_welford", True)
        yield torch.device("npu", torch.npu.current_device())


@pytest.fixture
def device(request, norm_device):
    dtype = request.node.callspec.params.get("dtype")
    if norm_device.type == "cuda" and dtype == torch.bfloat16:
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            pytest.skip("CUDA device does not support native bfloat16")

    # Keep shape and dtype variants from exhausting Dynamo's per-function recompile limit.
    torch._dynamo.reset()
    return norm_device


def get_dtype_tolerance(dtype):
    return DTYPE_CONFIG[dtype]["rtol"], DTYPE_CONFIG[dtype]["atol"]


# ============================================================
# 数据分布生成器 (脑图公共参数维度)
# ============================================================

def gen_data(kind, shape, dtype, device):
    """按脑图数据分布维度生成输入."""
    if kind == "normal":
        # 常规随机
        return torch.randn(shape, device=device, dtype=dtype) * 0.1
    elif kind == "large_mean":
        # 大均值 (大数吃小数场景): 数据漂移到 10000 附近, mean/var 计算
        # 中大数量级使小量级信息被浮点刻度吞掉, 触发中心化相消误差
        return (10000.0 + torch.randn(shape, device=device, dtype=torch.float32)).to(dtype)
    elif kind == "dynamic_range":
        # 大动态范围: 混合量级 1e-6 ~ 1e6 (fp16 上限 65504, 指数收紧到 ±4
        # 保证 mant*10^4*3σ < 65504 不溢出; fp32/bf16 可表示 1e6)
        max_exp = 4 if dtype == torch.float16 else 6
        exps = torch.randint(-max_exp, max_exp + 1, shape, device=device)
        mant = torch.randn(shape, device=device)
        return (mant * torch.pow(10.0, exps.float())).to(dtype)
    else:
        raise ValueError(f"unknown data kind: {kind}")


# ===========================================================================
# Test case definitions
# ===========================================================================

TEST_CASES = [
    # --- modelA series (float32, normalized_shape=[1024]) ---
    dict(name="modelA_286x64x1024", category="modelA", kind="modelA",
         y0_numel=286, shape_str="286x64x1024", dtype=torch.float32),
    dict(name="modelA_bs18_18x64x1024", category="modelA", kind="modelA",
         y0_numel=18, shape_str="18x64x1024", dtype=torch.float32),
    dict(name="modelA_bs36_36x64x1024", category="modelA", kind="modelA",
         y0_numel=36, shape_str="36x64x1024", dtype=torch.float32),
    dict(name="modelA_bs72_72x64x1024", category="modelA", kind="modelA",
         y0_numel=72, shape_str="72x64x1024", dtype=torch.float32),
    dict(name="modelA_bs143_143x64x1024", category="modelA", kind="modelA",
         y0_numel=143, shape_str="143x64x1024", dtype=torch.float32),

    # --- modelE1 series (float16, normalized_shape=[640]) ---
    dict(name="modelE1_381x80x640", category="modelE1", kind="modelE1",
         y0_numel=381, shape_str="381x80x640", dtype=torch.float16),
    dict(name="modelE1_bs24_24x80x640", category="modelE1", kind="modelE1",
         y0_numel=24, shape_str="24x80x640", dtype=torch.float16),
    dict(name="modelE1_bs48_48x80x640", category="modelE1", kind="modelE1",
         y0_numel=48, shape_str="48x80x640", dtype=torch.float16),
    dict(name="modelE1_bs96_96x80x640", category="modelE1", kind="modelE1",
         y0_numel=96, shape_str="96x80x640", dtype=torch.float16),
    dict(name="modelE1_bs190_190x80x640", category="modelE1", kind="modelE1",
         y0_numel=190, shape_str="190x80x640", dtype=torch.float16),

    # --- qcv3 series (float16) ---
    dict(name="qcv3_dual_reduction_512x80x640", category="qcv3_dual", kind="qcv3_dual",
         shape_str="512x80x640", dtype=torch.float16),
    dict(name="qcv3_hotspot_17000x512", category="qcv3_hotspot", kind="qcv3_hotspot",
         hotspot_shape=(17000, 512), shape_str="17000x512", dtype=torch.float16),
    dict(name="qcv3_hotspot_2192x512", category="qcv3_hotspot", kind="qcv3_hotspot",
         hotspot_shape=(2192, 512), shape_str="2192x512", dtype=torch.float16),

    # --- welford (float32, representative case) ---
    dict(name="welford_286x64x1024", category="welford", kind="welford",
         welford_shape=(286, 64, 1024), normalized_shape=[1024],
         shape_str="286x64x1024", dtype=torch.float32),

    # --- zj_model cases: cvr_stack (float16, native_layer_norm on stacked tensor) ---
    dict(name="cvr_stack_61x40x1536", category="cvr_stack", kind="cvr_stack",
         zj_rows=61, zj_aux=40, shape_str="61x40x1536", dtype=torch.float16),
    dict(name="cvr_stack_54x40x1536", category="cvr_stack", kind="cvr_stack",
         zj_rows=54, zj_aux=40, shape_str="54x40x1536", dtype=torch.float16),
    dict(name="cvr_stack_92x40x1536", category="cvr_stack", kind="cvr_stack",
         zj_rows=92, zj_aux=40, shape_str="92x40x1536", dtype=torch.float16),

    # --- zj_model cases: cvr_add_permute (float16, add+permute+LN) ---
    dict(name="cvr_add_permute_61x16x1024", category="cvr_add_permute", kind="cvr_add_permute",
         zj_rows=61, zj_aux=16, shape_str="61x16x1024", dtype=torch.float16),
    dict(name="cvr_add_permute_61x8x1024", category="cvr_add_permute", kind="cvr_add_permute",
         zj_rows=61, zj_aux=8, shape_str="61x8x1024", dtype=torch.float16),
    dict(name="cvr_add_permute_54x16x1024", category="cvr_add_permute", kind="cvr_add_permute",
         zj_rows=54, zj_aux=16, shape_str="54x16x1024", dtype=torch.float16),
    dict(name="cvr_add_permute_54x8x1024", category="cvr_add_permute", kind="cvr_add_permute",
         zj_rows=54, zj_aux=8, shape_str="54x8x1024", dtype=torch.float16),
    dict(name="cvr_add_permute_92x16x1024", category="cvr_add_permute", kind="cvr_add_permute",
         zj_rows=92, zj_aux=16, shape_str="92x16x1024", dtype=torch.float16),
    dict(name="cvr_add_permute_92x8x1024", category="cvr_add_permute", kind="cvr_add_permute",
         zj_rows=92, zj_aux=8, shape_str="92x8x1024", dtype=torch.float16),

    # --- zj_model cases: union_ln_mm (float16, LN + mm) ---
    dict(name="union_ln_mm_23x768", category="union_ln_mm", kind="union_ln_mm",
         zj_rows=23, shape_str="23x768", dtype=torch.float16),

    # --- zj_model cases: union_residual_ln1 (float16, residual + LN) ---
    dict(name="union_residual_ln1_23x1x768", category="union_residual_ln1", kind="union_residual_ln1",
         zj_rows=23, shape_str="23x1x768", dtype=torch.float16),
    dict(name="union_residual_ln1_115x1x768", category="union_residual_ln1", kind="union_residual_ln1",
         zj_rows=115, shape_str="115x1x768", dtype=torch.float16),

    # --- zj_model cases: union_residual_ln2 (float16, two residuals + LN) ---
    dict(name="union_residual_ln2_23x1x768", category="union_residual_ln2", kind="union_residual_ln2",
         zj_rows=23, shape_str="23x1x768", dtype=torch.float16),
    dict(name="union_residual_ln2_115x1x768", category="union_residual_ln2", kind="union_residual_ln2",
         zj_rows=115, shape_str="115x1x768", dtype=torch.float16),

    # --- zj_models inlined cases (self-contained, no external deps) ---
    dict(name="zj_v306_ln256_744x256", category="zj_ln256", kind="zj_inlined",
         forward_fn="forward_zj_v306_ln256_744x256", inputs_fn="make_inputs_zj_v306_ln256_744x256",
         shape_str="744x256", dtype=torch.float16),
    dict(name="zj_v306_ln512_2461x512", category="zj_ln512", kind="zj_inlined",
         forward_fn="forward_zj_v306_ln512_2461x512", inputs_fn="make_inputs_zj_v306_ln512_2461x512",
         shape_str="2461x512", dtype=torch.float16),
    dict(name="zj_v306_multi2ln_64_2461x8x64", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v306_multi2ln_64_2461x8x64", inputs_fn="make_inputs_zj_v306_multi2ln_64_2461x8x64",
         shape_str="2461x8x64", dtype=torch.float16),
    dict(name="zj_v306_multi2ln_64_5856x1x64", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v306_multi2ln_64_5856x1x64", inputs_fn="make_inputs_zj_v306_multi2ln_64_5856x1x64",
         shape_str="5856x1x64", dtype=torch.float16),
    dict(name="zj_v306_ln512_512", category="zj_ln512", kind="zj_inlined",
         forward_fn="forward_zj_v306_ln512_512", inputs_fn="make_inputs_zj_v306_ln512_512",
         shape_str="512", dtype=torch.float16),
    dict(name="zj_v306_multi2ln_32_744x8x32", category="zj_dual_ln32", kind="zj_inlined",
         forward_fn="forward_zj_v306_multi2ln_32_744x8x32", inputs_fn="make_inputs_zj_v306_multi2ln_32_744x8x32",
         shape_str="744x8x32", dtype=torch.float16),
    dict(name="zj_v306_ln64_5856x64", category="zj_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v306_ln64_5856x64", inputs_fn="make_inputs_zj_v306_ln64_5856x64",
         shape_str="5856x64", dtype=torch.float16),
    dict(name="zj_v306_ln64_64", category="zj_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v306_ln64_64", inputs_fn="make_inputs_zj_v306_ln64_64",
         shape_str="64", dtype=torch.float16),
    dict(name="zj_v306_multi3ln_64_61x64x64", category="zj_multi3_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v306_multi3ln_64_61x64x64", inputs_fn="make_inputs_zj_v306_multi3ln_64_61x64x64",
         shape_str="61x64x64", dtype=torch.float16),
    dict(name="zj_v306_multi2ln_64_61x64", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v306_multi2ln_64_61x64", inputs_fn="make_inputs_zj_v306_multi2ln_64_61x64",
         shape_str="61x64", dtype=torch.float16),
    dict(name="zj_v316fr_ln256_1216x256", category="zj_ln256", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_ln256_1216x256", inputs_fn="make_inputs_zj_v316fr_ln256_1216x256",
         shape_str="1216x256", dtype=torch.float16),
    dict(name="zj_v316fr_multi2ln_64_5184x1x64", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_multi2ln_64_5184x1x64", inputs_fn="make_inputs_zj_v316fr_multi2ln_64_5184x1x64",
         shape_str="5184x1x64", dtype=torch.float16),
    dict(name="zj_v316fr_multi2ln_32_1216x8x32", category="zj_dual_ln32", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_multi2ln_32_1216x8x32", inputs_fn="make_inputs_zj_v316fr_multi2ln_32_1216x8x32",
         shape_str="1216x8x32", dtype=torch.float16),
    dict(name="zj_v316fr_ln512_4854x512", category="zj_ln512", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_ln512_4854x512", inputs_fn="make_inputs_zj_v316fr_ln512_4854x512",
         shape_str="4854x512", dtype=torch.float16),
    dict(name="zj_v316fr_ln64_5184x64", category="zj_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_ln64_5184x64", inputs_fn="make_inputs_zj_v316fr_ln64_5184x64",
         shape_str="5184x64", dtype=torch.float16),
    dict(name="zj_v316fr_multi2ln_64_4854x8x64", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_multi2ln_64_4854x8x64", inputs_fn="make_inputs_zj_v316fr_multi2ln_64_4854x8x64",
         shape_str="4854x8x64", dtype=torch.float16),
    dict(name="zj_v316fr_multi3ln_64_54x64x64", category="zj_multi3_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_multi3ln_64_54x64x64", inputs_fn="make_inputs_zj_v316fr_multi3ln_64_54x64x64",
         shape_str="54x64x64", dtype=torch.float16),
    dict(name="zj_v316fr_multi3ln_64_54x64", category="zj_multi3_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_multi3ln_64_54x64", inputs_fn="make_inputs_zj_v316fr_multi3ln_64_54x64",
         shape_str="54x64", dtype=torch.float16),
    dict(name="zj_djw_multi2ln_32_32", category="zj_dual_ln32", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi2ln_32_32", inputs_fn="make_inputs_zj_djw_multi2ln_32_32",
         shape_str="32", dtype=torch.float16),
    dict(name="zj_djw_multi2ln_64_1", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi2ln_64_1", inputs_fn="make_inputs_zj_djw_multi2ln_64_1",
         shape_str="1", dtype=torch.float16),
    dict(name="zj_djw_multi2ln_64_1_1", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi2ln_64_1_1", inputs_fn="make_inputs_zj_djw_multi2ln_64_1_1",
         shape_str="1", dtype=torch.float16),
    dict(name="zj_djw_multi3ln_64_6505", category="zj_multi3_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi3ln_64_6505", inputs_fn="make_inputs_zj_djw_multi3ln_64_6505",
         shape_str="6505", dtype=torch.float16),
    dict(name="zj_djw_multi2ln_64_64", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi2ln_64_64", inputs_fn="make_inputs_zj_djw_multi2ln_64_64",
         shape_str="64", dtype=torch.float16),
    dict(name="zj_djw_ln256_256", category="zj_ln256", kind="zj_inlined",
         forward_fn="forward_zj_djw_ln256_256", inputs_fn="make_inputs_zj_djw_ln256_256",
         shape_str="256", dtype=torch.float16),
    dict(name="zj_djw_ln256_u3_368x256", category="zj_ln256", kind="zj_inlined",
         forward_fn="forward_zj_djw_ln256_u3_368x256", inputs_fn="make_inputs_zj_djw_ln256_u3_368x256",
         shape_str="u3_368x256", dtype=torch.float16),
    dict(name="zj_djw_multi5ln_32_32", category="zj_multi5_ln32", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi5ln_32_32", inputs_fn="make_inputs_zj_djw_multi5ln_32_32",
         shape_str="32", dtype=torch.float16),
    dict(name="zj_djw_ln512_u0_92x512", category="zj_ln512", kind="zj_inlined",
         forward_fn="forward_zj_djw_ln512_u0_92x512", inputs_fn="make_inputs_zj_djw_ln512_u0_92x512",
         shape_str="u0_92x512", dtype=torch.float16),
    dict(name="zj_djw_ln64_u24_368x64", category="zj_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_ln64_u24_368x64", inputs_fn="make_inputs_zj_djw_ln64_u24_368x64",
         shape_str="u24_368x64", dtype=torch.float16),
    dict(name="zj_djw_ln256_u3_368x256_1", category="zj_ln256", kind="zj_inlined",
         forward_fn="forward_zj_djw_ln256_u3_368x256_1", inputs_fn="make_inputs_zj_djw_ln256_u3_368x256_1",
         shape_str="u3_368x256", dtype=torch.float16),
    dict(name="zj_djw_multi3ln_64_64", category="zj_multi3_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi3ln_64_64", inputs_fn="make_inputs_zj_djw_multi3ln_64_64",
         shape_str="64", dtype=torch.float16),
    dict(name="zj_djw_multi3ln_32_32", category="zj_multi3_ln32", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi3ln_32_32", inputs_fn="make_inputs_zj_djw_multi3ln_32_32",
         shape_str="32", dtype=torch.float16),
    dict(name="zj_djw_multi2ln_512_512", category="zj_dual_ln512", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi2ln_512_512", inputs_fn="make_inputs_zj_djw_multi2ln_512_512",
         shape_str="512", dtype=torch.float16),
    dict(name="zj_djw_multi4ln_32_32", category="zj_multi4_ln32", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi4ln_32_32", inputs_fn="make_inputs_zj_djw_multi4ln_32_32",
         shape_str="32", dtype=torch.float16),
    dict(name="zj_djw_multi4ln_64_64", category="zj_multi4_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi4ln_64_64", inputs_fn="make_inputs_zj_djw_multi4ln_64_64",
         shape_str="64", dtype=torch.float16),
    dict(name="zj_djw_multi2ln_512_u0_92x512", category="zj_dual_ln512", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi2ln_512_u0_92x512", inputs_fn="make_inputs_zj_djw_multi2ln_512_u0_92x512",
         shape_str="u0_92x512", dtype=torch.float16),
    dict(name="zj_djw_multi3ln_64_64_1", category="zj_multi3_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi3ln_64_64_1", inputs_fn="make_inputs_zj_djw_multi3ln_64_64_1",
         shape_str="64", dtype=torch.float16),
    dict(name="zj_djw_multi4ln_64_1", category="zj_multi4_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi4ln_64_1", inputs_fn="make_inputs_zj_djw_multi4ln_64_1",
         shape_str="1", dtype=torch.float16),
]



# ===========================================================================
# Core: run one test case
# ===========================================================================

def build_forward_and_inputs(case, device_str):
    """Build forward function and input args for a test case."""
    kind = case["kind"]
    dtype = case["dtype"]

    if kind == "modelA":
        y0 = case["y0_numel"]
        fwd = make_forward_modelA(y0)
        args = make_inputs_modelA(y0, dtype, device_str)
    elif kind == "modelE1":
        y0 = case["y0_numel"]
        fwd = make_forward_modelE1(y0)
        args = make_inputs_modelE1(y0, dtype, device_str)
    elif kind == "qcv3_dual":
        fwd = forward_qcv3_dual_reduction
        args = make_inputs_qcv3_dual(dtype, device_str)
    elif kind == "qcv3_hotspot":
        shape = case["hotspot_shape"]
        fwd = make_forward_qcv3_hotspot(shape)
        args = make_inputs_qcv3_hotspot(shape, dtype, device_str)
    elif kind == "welford":
        shape = case["welford_shape"]
        norm_shape = case["normalized_shape"]
        fwd = make_forward_welford(norm_shape)
        args = make_inputs_welford(shape, norm_shape, dtype, device_str)

    # --- zj_model cases ---
    elif kind == "cvr_stack":
        rows, aux = case["zj_rows"], case["zj_aux"]
        fwd = make_forward_cvr_stack()
        args = make_inputs_cvr_stack(rows, aux, dtype, device_str)
    elif kind == "cvr_add_permute":
        rows, aux = case["zj_rows"], case["zj_aux"]
        fwd = make_forward_cvr_add_permute()
        args = make_inputs_cvr_add_permute(rows, aux, dtype, device_str)
    elif kind == "union_ln_mm":
        rows = case["zj_rows"]
        fwd = make_forward_union_ln_mm(rows)
        args = make_inputs_union_ln_mm(rows, dtype, device_str)
    elif kind == "union_residual_ln1":
        rows = case["zj_rows"]
        fwd = make_forward_union_residual_ln1(rows)
        args = make_inputs_union_residual_ln1(rows, dtype, device_str)
    elif kind == "union_residual_ln2":
        rows = case["zj_rows"]
        fwd = make_forward_union_residual_ln2(rows)
        args = make_inputs_union_residual_ln2(rows, dtype, device_str)
    elif kind == "zj_inlined":
        fwd = globals()[case["forward_fn"]]
        args = globals()[case["inputs_fn"]](device_str)
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return fwd, args

_LN_CASES = TEST_CASES


def _ln_case_tolerance(dtype, kind):
    """与 norm.py run_one_case 的容差口径保持一致."""
    if dtype == torch.float16 and kind in ("qcv3_dual", "union_ln_mm"):
        return 5e-2, 5e-2   # float16 dual-reduction / mm 放大误差
    if dtype == torch.float16:
        return 1e-2, 1e-2   # float16 general
    if dtype == torch.bfloat16:
        return 1e-2, 1e-2
    return 1e-3, 1e-3       # float32


def _ln_case_diff_info(e, i, atol, rtol):
    """生成 allclose 失败时的诊断信息: mismatch 数量 / 最大绝对差 / 最大相对差."""
    e64, i64 = e.detach().to("cpu").double(), i.detach().to("cpu").double()
    close = torch.isclose(e64, i64, atol=atol, rtol=rtol)
    n_mismatch = int((~close).sum())
    diff = (e64 - i64).abs()
    max_abs = diff.max()
    flat_idx = int(diff.flatten().argmax())   # 0维张量 .tolist() 返回 int, 直接转 int
    denom = i64.abs().clamp_min(1e-12)
    rel = diff / denom
    max_rel = rel.max()
    return (f"mismatch={n_mismatch}/{e64.numel()} "
            f"max_abs_diff={max_abs:.6g} at flat_idx={flat_idx} "
            f"max_rel_diff={max_rel:.6g}")


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_ln_integrated
@pytest.mark.parametrize("case", _LN_CASES, ids=lambda c: c["name"])
def test_TC_LN_INT_001_integrated_layernorm_accuracy(case, device):
    """
    TC_LN_INT_001: norm.py 集成 LayerNorm-family case 精度补充.
    Inductor 编译结果与 eager 对拍 (支持 tuple 输出).
    """
    fwd, args = build_forward_and_inputs(case, str(device))

    eager_out = fwd(*args)
    compiled_fn = torch.compile(fwd, backend="inductor", dynamic=False)
    inductor_out = compiled_fn(*(arg.clone() if isinstance(arg, torch.Tensor) else arg for arg in args))

    rtol, atol = _ln_case_tolerance(case["dtype"], case["kind"])
    if isinstance(eager_out, (tuple, list)):
        infos = [
            (idx, _ln_case_diff_info(e, i, atol, rtol))
            for idx, (e, i) in enumerate(zip(eager_out, inductor_out))
            if not torch.allclose(e.detach().to("cpu").float(),
                                  i.detach().to("cpu").float(),
                                  atol=atol, rtol=rtol)
        ]
        ok = not infos
        detail = "; ".join(f"[out{idx}] {info}" for idx, info in infos)
    else:
        ok = torch.allclose(eager_out.detach().to("cpu").float(),
                            inductor_out.detach().to("cpu").float(),
                            atol=atol, rtol=rtol)
        detail = (_ln_case_diff_info(eager_out, inductor_out, atol, rtol)
                  if not ok else "")
    assert ok, (f"[{case['name']}] accuracy mismatch "
                f"(rtol={rtol}, atol={atol}, dtype={case['dtype']}) {detail}")



# ============================================================
# 分支2: Norm 类算子精度矩阵
# ============================================================

# -------------------- TC_ENV_001: NPU Welford 配置检查 --------------------

def test_TC_ENV_001_env_var_preset(norm_device):
    """TC_ENV_001: 检查 NPU Inductor 实际使用的 Welford 配置。"""
    if norm_device.type != "npu":
        pytest.skip("Welford configuration check is specific to NPU Inductor")
    from torch_npu._inductor import config as npu_config

    assert npu_config.enable_welford


# -------------------- RMSNorm --------------------

def _rmsnorm_forward(x, weight, eps):
    return torch.nn.functional.rms_norm(x, x.shape[-1:], weight, eps)


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_rms
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("shape", [(4, 64), (2, 8, 256), (2, 4, 8, 32)])
def test_TC_RMS_001_rmsnorm_forward(dtype, shape, device):
    """TC_RMS_001: RMSNorm 前向精度, 常规随机 × shape 变体 × 全 dtype, 与 eager 对拍."""
    x = gen_data("normal", shape, dtype, device)
    weight = torch.randn(shape[-1], device=device, dtype=dtype) * 0.1

    def forward(x, weight):
        return _rmsnorm_forward(x, weight, EPSILON)

    eager_out = forward(x, weight)
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone(), weight.clone())
    torch.testing.assert_close(inductor_out, eager_out, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_rms
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("fusion_mode", ["pure", "pointwise", "residual"])
def test_TC_RMS_002_rmsnorm_fusion(dtype, fusion_mode, device):
    """TC_RMS_002: RMSNorm 融合形态精度 (pure / +pointwise / +residual)."""
    shape = (4, 128)
    x = gen_data("normal", shape, dtype, device)
    weight = torch.randn(shape[-1], device=device, dtype=dtype) * 0.1

    if fusion_mode == "pure":
        def forward(x, weight):
            return _rmsnorm_forward(x, weight, EPSILON)
    elif fusion_mode == "pointwise":
        def forward(x, weight):
            return torch.relu(_rmsnorm_forward(x, weight, EPSILON))
    else:
        def forward(x, weight):
            return _rmsnorm_forward(x, weight, EPSILON) + x

    eager_out = forward(x, weight)
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone(), weight.clone())
    torch.testing.assert_close(inductor_out, eager_out, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_rms
@pytest.mark.parametrize("dtype", [torch.float32])
def test_TC_RMS_003_rmsnorm_backward(dtype, device):
    """TC_RMS_003: RMSNorm 反向梯度精度, loss.backward() vs eager autograd."""
    shape = (4, 128)
    x1 = gen_data("normal", shape, dtype, device).requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    weight = torch.randn(shape[-1], device=device, dtype=dtype) * 0.1

    _rmsnorm_forward(x1, weight, EPSILON).sum().backward()
    compiled_fn = torch.compile(lambda x, w: _rmsnorm_forward(x, w, EPSILON), backend="inductor")
    _rmsnorm_forward_eager = compiled_fn(x2, weight).sum().backward()

    torch.testing.assert_close(x2.grad, x1.grad, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_rms
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("data_kind", ["large_mean", "dynamic_range"])
def test_TC_RMS_004_rmsnorm_stability(dtype, data_kind, device):
    """TC_RMS_004: RMSNorm 数值稳定性 (大均值/大动态范围), 与 eager 对比."""
    shape = (4, 512)
    x = gen_data(data_kind, shape, dtype, device)
    weight = torch.randn(shape[-1], device=device, dtype=dtype) * 0.1

    def forward(x, weight):
        return _rmsnorm_forward(x, weight, EPSILON)

    eager_out = forward(x.clone(), weight.clone())
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone(), weight.clone())
    rtol, atol = get_dtype_tolerance(dtype)
    torch.testing.assert_close(inductor_out, eager_out, rtol=rtol, atol=atol)


# -------------------- BatchNorm --------------------

BN_SHAPE = (2, 4, 8, 8)  # NCHW, 规约维 = N*H*W


def _bn_forward(x, weight, bias, eps):
    return torch.nn.functional.batch_norm(
        x, None, None, weight, bias, training=True, momentum=0.0, eps=eps)


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_bn
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
def test_TC_BN_001_batchnorm_forward(dtype, device):
    """TC_BN_001: BatchNorm 前向精度 (training 模式, 按通道规约), 与 eager 对拍."""
    x = gen_data("normal", BN_SHAPE, dtype, device)
    weight = torch.randn(BN_SHAPE[1], device=device, dtype=dtype) * 0.1
    bias = torch.randn(BN_SHAPE[1], device=device, dtype=dtype) * 0.1

    def forward(x, weight, bias):
        return _bn_forward(x, weight, bias, EPSILON)

    eager_out = forward(x, weight, bias)
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone(), weight.clone(), bias.clone())
    torch.testing.assert_close(inductor_out, eager_out, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_bn
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("fusion_mode", ["pure", "pointwise", "residual"])
def test_TC_BN_002_batchnorm_fusion(dtype, fusion_mode, device):
    """TC_BN_002: BatchNorm 融合形态精度 (pure / +pointwise / +residual)."""
    x = gen_data("normal", BN_SHAPE, dtype, device)
    weight = torch.randn(BN_SHAPE[1], device=device, dtype=dtype) * 0.1
    bias = torch.randn(BN_SHAPE[1], device=device, dtype=dtype) * 0.1

    if fusion_mode == "pure":
        def forward(x, weight, bias):
            return _bn_forward(x, weight, bias, EPSILON)
    elif fusion_mode == "pointwise":
        def forward(x, weight, bias):
            return torch.relu(_bn_forward(x, weight, bias, EPSILON))
    else:
        def forward(x, weight, bias):
            return _bn_forward(x, weight, bias, EPSILON) + x

    eager_out = forward(x, weight, bias)
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone(), weight.clone(), bias.clone())
    torch.testing.assert_close(inductor_out, eager_out, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_bn
@pytest.mark.parametrize("dtype", [torch.float32])
def test_TC_BN_003_batchnorm_backward(dtype, device):
    """TC_BN_003: BatchNorm 反向梯度精度, loss.backward() vs eager autograd."""
    x1 = gen_data("normal", BN_SHAPE, dtype, device).requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    weight = torch.randn(BN_SHAPE[1], device=device, dtype=dtype) * 0.1
    bias = torch.randn(BN_SHAPE[1], device=device, dtype=dtype) * 0.1

    _bn_forward(x1, weight, bias, EPSILON).sum().backward()
    compiled_fn = torch.compile(
        lambda x, w, b: _bn_forward(x, w, b, EPSILON), backend="inductor")
    compiled_fn(x2, weight, bias).sum().backward()

    torch.testing.assert_close(x2.grad, x1.grad, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


# -------------------- GroupNorm --------------------

GN_SHAPE = (2, 8, 8, 8)  # NCHW, num_groups=4, 规约维 = C/G*H*W


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_gn
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("num_groups", [1, 4, 8])
def test_TC_GN_001_groupnorm_forward(dtype, num_groups, device):
    """TC_GN_001: GroupNorm 前向精度 (多组规约切分), 与 eager 对拍."""
    x = gen_data("normal", GN_SHAPE, dtype, device)
    weight = torch.randn(GN_SHAPE[1], device=device, dtype=dtype) * 0.1
    bias = torch.randn(GN_SHAPE[1], device=device, dtype=dtype) * 0.1

    def forward(x, weight, bias):
        return torch.nn.functional.group_norm(x, num_groups, weight, bias, EPSILON)

    eager_out = forward(x, weight, bias)
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone(), weight.clone(), bias.clone())
    torch.testing.assert_close(inductor_out, eager_out, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_gn
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("fusion_mode", ["pure", "pointwise", "residual"])
def test_TC_GN_002_groupnorm_fusion(dtype, fusion_mode, device):
    """TC_GN_002: GroupNorm 融合形态精度 (pure / +pointwise / +residual)."""
    x = gen_data("normal", GN_SHAPE, dtype, device)
    weight = torch.randn(GN_SHAPE[1], device=device, dtype=dtype) * 0.1
    bias = torch.randn(GN_SHAPE[1], device=device, dtype=dtype) * 0.1

    if fusion_mode == "pure":
        def forward(x, weight, bias):
            return torch.nn.functional.group_norm(x, 4, weight, bias, EPSILON)
    elif fusion_mode == "pointwise":
        def forward(x, weight, bias):
            return torch.relu(torch.nn.functional.group_norm(x, 4, weight, bias, EPSILON))
    else:
        def forward(x, weight, bias):
            return torch.nn.functional.group_norm(x, 4, weight, bias, EPSILON) + x

    eager_out = forward(x, weight, bias)
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone(), weight.clone(), bias.clone())
    torch.testing.assert_close(inductor_out, eager_out, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_gn
@pytest.mark.parametrize("dtype", [torch.float32])
def test_TC_GN_003_groupnorm_backward(dtype, device):
    """TC_GN_003: GroupNorm 反向梯度精度, loss.backward() vs eager autograd."""
    x1 = gen_data("normal", GN_SHAPE, dtype, device).requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    weight = torch.randn(GN_SHAPE[1], device=device, dtype=dtype) * 0.1
    bias = torch.randn(GN_SHAPE[1], device=device, dtype=dtype) * 0.1

    torch.nn.functional.group_norm(x1, 4, weight, bias, EPSILON).sum().backward()
    compiled_fn = torch.compile(
        lambda x, w, b: torch.nn.functional.group_norm(x, 4, w, b, EPSILON),
        backend="inductor")
    compiled_fn(x2, weight, bias).sum().backward()

    torch.testing.assert_close(x2.grad, x1.grad, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


# -------------------- InstanceNorm --------------------

IN_SHAPE = (2, 4, 16, 16)  # NCHW, 每样本每通道独立规约 (H*W)


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_in
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
def test_TC_IN_001_instancenorm_forward(dtype, device):
    """TC_IN_001: InstanceNorm 前向精度 (每样本每通道独立规约), 与 eager 对拍."""
    x = gen_data("normal", IN_SHAPE, dtype, device)

    def forward(x):
        return torch.nn.functional.instance_norm(x, eps=EPSILON)

    eager_out = forward(x)
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone())
    torch.testing.assert_close(inductor_out, eager_out, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_in
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("fusion_mode", ["pure", "pointwise", "residual"])
def test_TC_IN_002_instancenorm_fusion(dtype, fusion_mode, device):
    """TC_IN_002: InstanceNorm 融合形态精度 (pure / +pointwise / +residual)."""
    x = gen_data("normal", IN_SHAPE, dtype, device)

    if fusion_mode == "pure":
        def forward(x):
            return torch.nn.functional.instance_norm(x, eps=EPSILON)
    elif fusion_mode == "pointwise":
        def forward(x):
            return torch.relu(torch.nn.functional.instance_norm(x, eps=EPSILON))
    else:
        def forward(x):
            return torch.nn.functional.instance_norm(x, eps=EPSILON) + x

    eager_out = forward(x)
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone())
    torch.testing.assert_close(inductor_out, eager_out, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_in
@pytest.mark.parametrize("dtype", [torch.float32])
def test_TC_IN_003_instancenorm_backward(dtype, device):
    """TC_IN_003: InstanceNorm 反向梯度精度, loss.backward() vs eager autograd."""
    x1 = gen_data("normal", IN_SHAPE, dtype, device).requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)

    torch.nn.functional.instance_norm(x1, eps=EPSILON).sum().backward()
    compiled_fn = torch.compile(
        lambda x: torch.nn.functional.instance_norm(x, eps=EPSILON),
        backend="inductor")
    compiled_fn(x2).sum().backward()

    torch.testing.assert_close(x2.grad, x1.grad, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_in
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("data_kind", ["large_mean", "dynamic_range"])
def test_TC_IN_004_instancenorm_stability(dtype, data_kind, device):
    """TC_IN_004: InstanceNorm 数值稳定性 (大均值/大动态范围), 与 eager 对比."""
    x = gen_data(data_kind, IN_SHAPE, dtype, device)

    def forward(x):
        return torch.nn.functional.instance_norm(x, eps=EPSILON)

    eager_out = forward(x.clone())
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone())
    rtol, atol = get_dtype_tolerance(dtype)
    torch.testing.assert_close(inductor_out, eager_out, rtol=rtol, atol=atol)


# ============================================================
# 分支3: 小规约与大规约精度
# 两种规约规模来自 NPU 的 persistent / 非 persistent 用例设计。
# CUDA 和 NPU 均比较编译输出与 eager，由各自的 Inductor 选择归约策略。
# ============================================================

@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_simd
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
def test_TC_SIMD_001_persistent_reduction_path(dtype, device):
    """
    TC_SIMD_001: 小规约精度验证 (rnumel < 4096).
    载体: 存量 shape (381, 80, 640), 规约长度 640 < 4096.
    torch.compile 触发 inductor codegen, 验证编译成功且结果与 eager 一致.
    """
    shape = (381, 80, 640)
    x = gen_data("normal", shape, dtype, device)
    weight = torch.randn(shape[-1], device=device, dtype=dtype) * 0.1
    bias = torch.randn(shape[-1], device=device, dtype=dtype) * 0.1

    def forward(x, weight, bias):
        return torch.nn.functional.layer_norm(x, shape[-1:], weight, bias, EPSILON)

    eager_out = forward(x, weight, bias)
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone(), weight.clone(), bias.clone())
    torch.testing.assert_close(inductor_out, eager_out, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))
    assert inductor_out.shape == eager_out.shape
    assert not torch.any(torch.isnan(inductor_out)), "output contains NaN"


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_simd
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
def test_TC_SIMD_002_non_persistent_reduction_path(dtype, device):
    """
    TC_SIMD_002: 大规约精度验证 (rnumel > 4096).
    载体: layernorm, shape (2, 4096, 8192), 规约长度 8192 > 4096.
    torch.compile 触发 inductor codegen, 验证编译成功且结果与 eager 一致.
    """
    shape = (2, 4096, 8192)
    x = gen_data("normal", shape, dtype, device)
    weight = torch.randn(shape[-1], device=device, dtype=dtype) * 0.1
    bias = torch.randn(shape[-1], device=device, dtype=dtype) * 0.1

    def forward(x, weight, bias):
        return torch.nn.functional.layer_norm(x, shape[-1:], weight, bias, EPSILON)

    eager_out = forward(x, weight, bias)
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone(), weight.clone(), bias.clone())
    torch.testing.assert_close(inductor_out, eager_out, **dict(
        zip(("rtol", "atol"), get_dtype_tolerance(dtype))))
    assert inductor_out.shape == eager_out.shape
    assert not torch.any(torch.isnan(inductor_out)), "output contains NaN"


# ============================================================
# 分支4: 全归约用例 (r轴是规约轴, x轴等于1)
# 整张量规约输出标量: var_mean(dim=None), welford 三元组覆盖
# 单一全量规约实例的场景.
# ============================================================

@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_full_reduce
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("shape", [(8192,), (128, 64), (8, 16, 64)])
def test_TC_FULL_001_full_reduction_var_mean(dtype, shape, device):
    """
    TC_FULL_001: 全归约 — r轴为全量规约轴, x轴等于1.
    torch.var_mean(x, dim=None) 将整张量规约为标量 (x轴=1),
    验证 welford 路径下编译结果与 eager 一致.
    """
    x = gen_data("normal", shape, dtype, device)

    def forward(x):
        return torch.var_mean(x, correction=0, keepdim=False)

    eager_var, eager_mean = forward(x)
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_var, inductor_mean = compiled_fn(x.clone())

    rtol, atol = get_dtype_tolerance(dtype)
    torch.testing.assert_close(inductor_var, eager_var, rtol=rtol, atol=atol)
    torch.testing.assert_close(inductor_mean, eager_mean, rtol=rtol, atol=atol)


# ============================================================
# 分支5: 尾块有效计数与静态数值稳定 (norm类大数吃小数)
# 非整除规约长度触发尾块 mask, padding 元素不计入 count、
# 不贡献中心化 m2 (fix5); 大均值数据验证大数吃小数下结果稳定.
# ============================================================

@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_tail_block
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("rnumel", [4095, 4097, 6143, 8191])
def test_TC_TAIL_001_tail_block_large_mean(dtype, rnumel, device):
    """
    TC_TAIL_001: 尾块有效计数与大数吃小数稳定性.
    规约长度非整除 (rnumel ∈ {4095, 4097, 6143, 8191}) 触发尾块 mask;
    输入为大均值 10000+randn (大数吃小数场景), 编译结果与 eager 对齐.
    """
    shape = (2, rnumel)
    x = gen_data("large_mean", shape, dtype, device)
    weight = torch.randn(rnumel, device=device, dtype=dtype) * 0.1
    bias = torch.randn(rnumel, device=device, dtype=dtype) * 0.1

    def forward(x, weight, bias):
        return torch.nn.functional.layer_norm(x, (rnumel,), weight, bias, EPSILON)

    eager_out = forward(x.clone(), weight.clone(), bias.clone())
    compiled_fn = torch.compile(forward, backend="inductor")
    inductor_out = compiled_fn(x.clone(), weight.clone(), bias.clone())

    rtol, atol = get_dtype_tolerance(dtype)
    torch.testing.assert_close(inductor_out, eager_out, rtol=rtol, atol=atol)
    assert not torch.any(torch.isnan(inductor_out)), "output contains NaN"


@pytest.mark.layernorm_welford
@pytest.mark.ai_generated
@pytest.mark.scenario_tail_block
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=["fp32", "fp16", "bf16"])
def test_TC_TAIL_002_extreme_reduction_dims(dtype, device):
    """
    TC_TAIL_002: 极小/极大归约维度 (rnumel ∈ {1, 8192}) 下 welford 正确性.
    脑图公共参数维度: 极小/极大归约维度覆盖.
    """
    for rnumel in [1, 8192]:
        shape = (4, rnumel)
        x = gen_data("normal", shape, dtype, device)
        weight = torch.ones(rnumel, device=device, dtype=dtype)
        bias = torch.zeros(rnumel, device=device, dtype=dtype)

        def forward(x, weight, bias):
            return torch.nn.functional.layer_norm(x, (rnumel,), weight, bias, EPSILON)

        eager_out = forward(x, weight, bias)
        compiled_fn = torch.compile(forward, backend="inductor")
        inductor_out = compiled_fn(x.clone(), weight.clone(), bias.clone())
        torch.testing.assert_close(inductor_out, eager_out, **dict(
            zip(("rtol", "atol"), get_dtype_tolerance(dtype))))


# ============================================================
# 分支6: norm.py 集成 LayerNorm-family case 精度补充
# 复用 norm.py 的 TEST_CASES 与 build_forward_and_inputs
# (modelA/modelE1/qcv3/welford/cvr_stack/cvr_add_permute/
#  union_ln_mm/union_residual_ln1_2/zj_inlined 共 65 个 case),
# 逐 case 编译并与 eager 对拍。
# ============================================================

# ===========================================================================
# Forward factory functions
# ===========================================================================

def make_forward_modelA(y0_numel, eps=EPSILON):
    """modelA: permute(0,2,1,3) + clone + view(Y0,64,1024) + native_layer_norm([1024])."""
    def forward(view_9, arg9_1, arg10_1):
        permute_3 = torch.ops.aten.permute.default(view_9, [0, 2, 1, 3]); view_9 = None
        clone_6 = torch.ops.aten.clone.default(permute_3, memory_format=torch.contiguous_format); permute_3 = None
        view_10 = torch.ops.aten.view.default(clone_6, [y0_numel, 64, 1024]); clone_6 = None
        output, _, _ = torch.ops.aten.native_layer_norm.default(view_10, [1024], arg9_1, arg10_1, eps)
        return output
    return forward


def make_forward_modelE1(y0_numel, eps=EPSILON):
    """modelE1: view(-1,80,80,8) + permute(0,2,1,3) + clone + view(Y0,80,640) + native_layer_norm([640])."""
    def forward(arg0_1, arg1_1, arg2_1, arg3_1):
        view = torch.ops.aten.view.default(arg0_1, [-1, 80, 80, 8]); arg0_1 = None
        permute = torch.ops.aten.permute.default(view, [0, 2, 1, 3]); view = None
        clone = torch.ops.aten.clone.default(permute, memory_format=torch.contiguous_format); permute = None
        view_1 = torch.ops.aten.view.default(clone, [y0_numel, 80, 640]); clone = None
        result, _, _ = torch.ops.aten.native_layer_norm.default(view_1, [640], arg1_1, arg2_1, eps)
        return result
    return forward


def forward_qcv3_dual_reduction(x, bmm, bias1, w1, b1, w2, b2):
    """qcv3 dual-reduction: add+permute+add+LN1 + view+permute+reshape+LN2."""
    value = torch.ops.aten.add.Tensor(bmm, bias1)
    value = torch.ops.aten.permute.default(value, [1, 0, 2])
    value = torch.ops.aten.add.Tensor(x, value)
    ln1_out, mean, rstd = torch.ops.aten.native_layer_norm.default(value, [640], w1, b1, 1e-6)
    transposed = ln1_out.view(512, 80, 80, 8).permute(0, 2, 1, 3).reshape(512, 80, 640)
    out, _, _ = torch.ops.aten.native_layer_norm.default(transposed, [640], w2, b2, 1e-6)
    return out, mean, rstd


def make_forward_qcv3_hotspot(shape, eps=EPSILON):
    """qcv3 hotspot: two consecutive native_layer_norm([512])."""
    norm_shape = [shape[-1]]
    def forward(input_tensor, weight_1, bias_1, weight_2, bias_2):
        first = torch.ops.aten.native_layer_norm.default(input_tensor, norm_shape, weight_1, bias_1, eps)[0]
        second = torch.ops.aten.native_layer_norm.default(first, norm_shape, weight_2, bias_2, eps)[0]
        return first, second
    return forward


def make_forward_welford(normalized_shape, eps=EPSILON):
    """welford: simple native_layer_norm (representative case)."""
    def forward(x, weight, bias):
        return torch.ops.aten.native_layer_norm.default(x, normalized_shape, weight, bias, eps)[0]
    return forward


# --- zj_model cases (from zj_model_native_layernorm_forward_cases_20261120) ---

def make_forward_cvr_stack(eps=1e-9):
    """cvr_stack: native_layer_norm on stacked tensor [ROWS, AUX, 1536], no weight/bias."""
    def forward(x):
        return torch.ops.aten.native_layer_norm.default(x, [1536], None, None, eps)
    return forward


def make_forward_cvr_add_permute(eps=1e-9):
    """cvr_add_permute: add + permute(1,0,2) + native_layer_norm([1024]), no weight/bias."""
    def forward(x, bias):
        value = torch.ops.aten.permute.default(torch.ops.aten.add.Tensor(x, bias), [1, 0, 2])
        return torch.ops.aten.native_layer_norm.default(value, [1024], None, None, eps)
    return forward


def make_forward_union_ln_mm(rows, eps=1e-4):
    """union_ln_mm: native_layer_norm([768]) + reshape + mm."""
    def forward(x, weight, bias, linear_weight):
        normalized = torch.ops.aten.native_layer_norm.default(x, [768], weight, bias, eps)[0]
        return torch.ops.aten.mm.default(normalized.reshape(rows, 768), linear_weight.t())
    return forward


def make_forward_union_residual_ln1(rows, eps=1e-4):
    """union_residual_ln1: (mm + bias).reshape(rows,1,768) + residual, then native_layer_norm([768])."""
    def forward(mm, mm_bias, residual, weight, bias):
        value = (mm + mm_bias).reshape(rows, 1, 768) + residual
        return torch.ops.aten.native_layer_norm.default(value, [768], weight, bias, eps)
    return forward


def make_forward_union_residual_ln2(rows, eps=1e-4):
    """union_residual_ln2: two (mm + bias) chains + residual, then native_layer_norm([768])."""
    def forward(mm0, bias0, mm1, bias1, residual, weight, bias):
        first = (mm0 + bias0).reshape(rows, 1, 768) + residual
        value = (mm1 + bias1).reshape(rows, 1, 768) + first
        return torch.ops.aten.native_layer_norm.default(value, [768], weight, bias, eps)
    return forward


# ==============================================================================
# zj_models INLINED cases — FULLY SELF-CONTAINED (no external file deps)
# Each case has its own forward + make_inputs function hardcoded below.
# ==============================================================================

def _contiguous_stride(shape):
    """Compute contiguous strides for a shape."""
    strides = []
    s = 1
    for dim in reversed(shape):
        strides.append(s)
        s *= dim
    return list(reversed(strides))


# --- Original 28 cases: input construction functions ---

def make_inputs_modelA(y0_numel, dtype, device_str):
    """Construct modelA inputs: 4D view tensor + weight + bias."""
    arg10_1 = rand_strided((1024,), (1,), device=device_str, dtype=dtype)            # bias
    arg9_1 = rand_strided((1024,), (1,), device=device_str, dtype=dtype)             # weight
    buf39 = rand_strided((y0_numel, 64, 64, 16), (65536, 16, 1024, 1), device=device_str, dtype=dtype)
    return (buf39, arg9_1, arg10_1)


def make_inputs_modelE1(y0_numel, dtype, device_str):
    """Construct modelE1 inputs: 3D tensor + weight + bias + unused tensor."""
    arg0_1 = rand_strided((y0_numel, 80, 640), (51200, 640, 1), device=device_str, dtype=dtype)
    arg1_1 = rand_strided((640,), (1,), device=device_str, dtype=dtype)              # weight
    arg2_1 = rand_strided((640,), (1,), device=device_str, dtype=dtype)              # bias
    arg3_1 = rand_strided((80, 640, 80), (51200, 80, 1), device=device_str, dtype=dtype)  # unused
    return (arg0_1, arg1_1, arg2_1, arg3_1)


def make_inputs_qcv3_dual(dtype, device_str):
    """Construct qcv3 dual-reduction inputs (BATCH=512)."""
    batch = 512
    return (
        rand_strided((batch, 80, 640), (51200, 640, 1), device=device_str, dtype=dtype),
        rand_strided((80, batch, 640), (batch * 640, 640, 1), device=device_str, dtype=dtype),
        rand_strided((80, 1, 640), (640, 640, 1), device=device_str, dtype=dtype),
        rand_strided((640,), (1,), device=device_str, dtype=dtype),
        rand_strided((640,), (1,), device=device_str, dtype=dtype),
        rand_strided((640,), (1,), device=device_str, dtype=dtype),
        rand_strided((640,), (1,), device=device_str, dtype=dtype),
    )


def make_inputs_qcv3_hotspot(shape, dtype, device_str):
    """Construct qcv3 hotspot inputs."""
    norm_dim = shape[-1]
    return (
        rand_strided(shape, (shape[-1], 1), device=device_str, dtype=dtype),
        rand_strided((norm_dim,), (1,), device=device_str, dtype=dtype),
        rand_strided((norm_dim,), (1,), device=device_str, dtype=dtype),
        rand_strided((norm_dim,), (1,), device=device_str, dtype=dtype),
        rand_strided((norm_dim,), (1,), device=device_str, dtype=dtype),
    )


def make_inputs_welford(shape, normalized_shape, dtype, device_str):
    """Construct welford inputs."""
    strides = []
    stride = 1
    for s in reversed(shape):
        strides.append(stride)
        stride *= s
    strides = tuple(reversed(strides))
    return (
        rand_strided(shape, strides, device=device_str, dtype=dtype),
        rand_strided(tuple(normalized_shape), (1,), device=device_str, dtype=dtype),
        rand_strided(tuple(normalized_shape), (1,), device=device_str, dtype=dtype),
    )


def make_inputs_cvr_stack(rows, aux, dtype, device_str):
    """Construct cvr_stack inputs: x [ROWS, AUX, 1536]."""
    return (
        rand_strided((rows, aux, 1536), (aux * 1536, 1536, 1), device=device_str, dtype=dtype),
    )


def make_inputs_cvr_add_permute(rows, aux, dtype, device_str):
    """Construct cvr_add_permute inputs: x [AUX, ROWS, 1024] + bias [AUX, 1, 1024]."""
    return (
        rand_strided((aux, rows, 1024), (rows * 1024, 1024, 1), device=device_str, dtype=dtype),
        rand_strided((aux, 1, 1024), (1024, 1024, 1), device=device_str, dtype=dtype),
    )


def make_inputs_union_ln_mm(rows, dtype, device_str):
    """Construct union_ln_mm inputs: x [ROWS,1,768] + weight/bias [768] + linear_weight [768,768]."""
    return (
        rand_strided((rows, 1, 768), (768, 768, 1), device=device_str, dtype=dtype),
        rand_strided((768,), (1,), device=device_str, dtype=dtype),
        rand_strided((768,), (1,), device=device_str, dtype=dtype),
        rand_strided((768, 768), (768, 1), device=device_str, dtype=dtype),
    )


def make_inputs_union_residual_ln1(rows, dtype, device_str):
    """Construct union_residual_ln1 inputs.

    residual has transposed stride (768, rows*768, 1) for shape (rows, 1, 768).
    """
    residual = empty_strided((rows, 1, 768), (768, rows * 768, 1), device=device_str, dtype=dtype)
    residual.normal_()
    return (
        rand_strided((rows, 768), (768, 1), device=device_str, dtype=dtype),       # mm
        rand_strided((768,), (1,), device=device_str, dtype=dtype),                # mm_bias
        residual,                                                                   # residual
        rand_strided((768,), (1,), device=device_str, dtype=dtype),                # weight
        rand_strided((768,), (1,), device=device_str, dtype=dtype),                # bias
    )


def make_inputs_union_residual_ln2(rows, dtype, device_str):
    """Construct union_residual_ln2 inputs (two mm chains + residual)."""
    residual = empty_strided((rows, 1, 768), (768, rows * 768, 1), device=device_str, dtype=dtype)
    residual.normal_()
    return (
        rand_strided((rows, 768), (768, 1), device=device_str, dtype=dtype),       # mm0
        rand_strided((768,), (1,), device=device_str, dtype=dtype),                # bias0
        rand_strided((rows, 768), (768, 1), device=device_str, dtype=dtype),       # mm1
        rand_strided((768,), (1,), device=device_str, dtype=dtype),                # bias1
        residual,                                                                   # residual
        rand_strided((768,), (1,), device=device_str, dtype=dtype),                # weight
        rand_strided((768,), (1,), device=device_str, dtype=dtype),                # bias
    )


# --- Auto-generated inlined zj_models cases (self-contained, no external deps) ---

def forward_zj_v306_ln256_744x256(arg686_1, arg687_1, mul_1437):
    native_layer_norm_40 = torch.ops.aten.native_layer_norm.default(mul_1437, [256], arg686_1, arg687_1, 1e-06)
    getitem_158 = native_layer_norm_40[0]
    return (getitem_158,)

def make_inputs_zj_v306_ln256_744x256(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([256], torch.float16)  # contiguous
    _inp1 = _rand([256], torch.float16)  # contiguous
    _inp2 = _rand([744, 256], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_v306_ln512_2461x512(arg539_1, arg540_1, mul_467):
    native_layer_norm_15 = torch.ops.aten.native_layer_norm.default(mul_467, [512], arg539_1, arg540_1, 1e-06)
    getitem_58 = native_layer_norm_15[0]
    return (getitem_58,)

def make_inputs_zj_v306_ln512_2461x512(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([512], torch.float16)  # contiguous
    _inp1 = _rand([512], torch.float16)  # contiguous
    _inp2 = _rand([2461, 512], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_v306_multi2ln_64_2461x8x64(arg503_1, arg504_1, arg505_1, arg506_1, view_256, view_257):
    native_layer_norm_8 = torch.ops.aten.native_layer_norm.default(view_256, [64], arg503_1, arg504_1, 1e-06)
    getitem_31 = native_layer_norm_8[0]
    native_layer_norm_9 = torch.ops.aten.native_layer_norm.default(view_257, [64], arg505_1, arg506_1, 1e-06)
    getitem_34 = native_layer_norm_9[0]
    return (getitem_31, getitem_34)

def make_inputs_zj_v306_multi2ln_64_2461x8x64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([2461, 8, 64], torch.float16)  # contiguous
    _inp5 = _rand([2461, 8, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v306_multi2ln_64_5856x1x64(arg1189_1, arg1190_1, arg1191_1, arg1192_1, view_468, view_469):
    native_layer_norm_116 = torch.ops.aten.native_layer_norm.default(view_468, [64], arg1189_1, arg1190_1, 1e-06)
    getitem_482 = native_layer_norm_116[0]
    native_layer_norm_117 = torch.ops.aten.native_layer_norm.default(view_469, [64], arg1191_1, arg1192_1, 1e-06)
    getitem_485 = native_layer_norm_117[0]
    return (getitem_482, getitem_485)

def make_inputs_zj_v306_multi2ln_64_5856x1x64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([5856, 1, 64], torch.float16)  # contiguous
    _inp5 = _rand([5856, 1, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v306_ln512_512(arg508_1, arg509_1, arg510_1, getitem_25, mm_default_173):
    add_tensor_174 = torch.ops.aten.add.Tensor(arg508_1, mm_default_173)
    add_133 = torch.ops.aten.add.Tensor(add_tensor_174, getitem_25)
    div_84 = torch.ops.aten.div.Tensor(add_133, 50)
    tanh_15 = torch.ops.aten.tanh.default(div_84)
    mul_256 = torch.ops.aten.mul.Tensor(50, tanh_15)
    native_layer_norm_10 = torch.ops.aten.native_layer_norm.default(mul_256, [512], arg509_1, arg510_1, 1e-06)
    getitem_40 = native_layer_norm_10[0]
    return (mul_256, getitem_40)

def make_inputs_zj_v306_ln512_512(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([512], torch.float16)  # contiguous
    _inp1 = _rand([512], torch.float16)  # contiguous
    _inp2 = _rand([512], torch.float16)  # contiguous
    _inp3 = _rand([2461, 512], torch.float16)  # contiguous
    _inp4 = _rand([2461, 512], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4,)

def forward_zj_v306_multi2ln_32_744x8x32(arg716_1, arg717_1, arg718_1, arg719_1, view_311, view_312):
    native_layer_norm_45 = torch.ops.aten.native_layer_norm.default(view_311, [32], arg716_1, arg717_1, 1e-06)
    getitem_176 = native_layer_norm_45[0]
    native_layer_norm_46 = torch.ops.aten.native_layer_norm.default(view_312, [32], arg718_1, arg719_1, 1e-06)
    getitem_179 = native_layer_norm_46[0]
    return (getitem_176, getitem_179)

def make_inputs_zj_v306_multi2ln_32_744x8x32(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([32], torch.float16)  # contiguous
    _inp1 = _rand([32], torch.float16)  # contiguous
    _inp2 = _rand([32], torch.float16)  # contiguous
    _inp3 = _rand([32], torch.float16)  # contiguous
    _inp4 = _rand([744, 8, 32], torch.float16)  # contiguous
    _inp5 = _rand([744, 8, 32], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v306_ln64_5856x64(arg1157_1, arg1158_1, empty_113):
    native_layer_norm_110 = torch.ops.aten.native_layer_norm.default(empty_113, [64], arg1157_1, arg1158_1, 1e-06)
    getitem_461 = native_layer_norm_110[0]
    return (getitem_461,)

def make_inputs_zj_v306_ln64_5856x64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([5856, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_v306_ln64_64(arg1172_1, arg1173_1, arg1174_1, getitem_461, mm_default_77):
    add_tensor_78 = torch.ops.aten.add.Tensor(arg1172_1, mm_default_77)
    add_3483 = torch.ops.aten.add.Tensor(add_tensor_78, getitem_461)
    div_132 = torch.ops.aten.div.Tensor(add_3483, 50)
    tanh_63 = torch.ops.aten.tanh.default(div_132)
    mul_4259 = torch.ops.aten.mul.Tensor(50, tanh_63)
    native_layer_norm_114 = torch.ops.aten.native_layer_norm.default(mul_4259, [64], arg1173_1, arg1174_1, 1e-06)
    getitem_476 = native_layer_norm_114[0]
    return (mul_4259, getitem_476)

def make_inputs_zj_v306_ln64_64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([5856, 64], torch.float16)  # contiguous
    _inp4 = _rand([5856, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4,)

def forward_zj_v306_multi3ln_64_61x64x64(
    arg420_1, arg421_1, arg441_1, arg442_1, arg462_1, arg463_1, add_14, add_15, add_16
):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(add_14, [64], arg420_1, arg421_1, 1e-06)
    getitem = native_layer_norm[0]
    native_layer_norm_2 = torch.ops.aten.native_layer_norm.default(add_15, [64], arg441_1, arg442_1, 1e-06)
    getitem_6 = native_layer_norm_2[0]
    native_layer_norm_4 = torch.ops.aten.native_layer_norm.default(add_16, [64], arg462_1, arg463_1, 1e-06)
    getitem_12 = native_layer_norm_4[0]
    return (getitem, getitem_6, getitem_12)

def make_inputs_zj_v306_multi3ln_64_61x64x64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([64], torch.float16)  # contiguous
    _inp5 = _rand([64], torch.float16)  # contiguous
    _inp6 = _rand([61, 64, 64], torch.float16)  # contiguous
    _inp7 = _rand([61, 300, 64], torch.float16)  # contiguous
    _inp8 = _rand([61, 56, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8,)

def forward_zj_v306_multi2ln_64_61x64(arg449_1, arg450_1, arg470_1, arg471_1, squeeze_1, squeeze_2):
    native_layer_norm_3 = torch.ops.aten.native_layer_norm.default(squeeze_1, [64], arg449_1, arg450_1, 1e-06)
    getitem_9 = native_layer_norm_3[0]
    native_layer_norm_5 = torch.ops.aten.native_layer_norm.default(squeeze_2, [64], arg470_1, arg471_1, 1e-06)
    getitem_15 = native_layer_norm_5[0]
    return (getitem_9, getitem_15)

def make_inputs_zj_v306_multi2ln_64_61x64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([61, 64], torch.float16)  # contiguous
    _inp5 = _rand([61, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v316fr_ln256_1216x256(arg752_1, arg753_1, mul_1905):
    native_layer_norm_52 = torch.ops.aten.native_layer_norm.default(mul_1905, [256], arg752_1, arg753_1, 1e-06)
    getitem_203 = native_layer_norm_52[0]
    return (getitem_203,)

def make_inputs_zj_v316fr_ln256_1216x256(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([256], torch.float16)  # contiguous
    _inp1 = _rand([256], torch.float16)  # contiguous
    _inp2 = _rand([1216, 256], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_v316fr_multi2ln_64_5184x1x64(arg1167_1, arg1168_1, arg1169_1, arg1170_1, view_452, view_453):
    native_layer_norm_112 = torch.ops.aten.native_layer_norm.default(view_452, [64], arg1167_1, arg1168_1, 1e-06)
    getitem_467 = native_layer_norm_112[0]
    native_layer_norm_113 = torch.ops.aten.native_layer_norm.default(view_453, [64], arg1169_1, arg1170_1, 1e-06)
    getitem_470 = native_layer_norm_113[0]
    return (getitem_467, getitem_470)

def make_inputs_zj_v316fr_multi2ln_64_5184x1x64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([5184, 1, 64], torch.float16)  # contiguous
    _inp5 = _rand([5184, 1, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v316fr_multi2ln_32_1216x8x32(arg716_1, arg717_1, arg718_1, arg719_1, view_305, view_306):
    native_layer_norm_45 = torch.ops.aten.native_layer_norm.default(view_305, [32], arg716_1, arg717_1, 1e-06)
    getitem_176 = native_layer_norm_45[0]
    native_layer_norm_46 = torch.ops.aten.native_layer_norm.default(view_306, [32], arg718_1, arg719_1, 1e-06)
    getitem_179 = native_layer_norm_46[0]
    return (getitem_176, getitem_179)

def make_inputs_zj_v316fr_multi2ln_32_1216x8x32(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([32], torch.float16)  # contiguous
    _inp1 = _rand([32], torch.float16)  # contiguous
    _inp2 = _rand([32], torch.float16)  # contiguous
    _inp3 = _rand([32], torch.float16)  # contiguous
    _inp4 = _rand([1216, 8, 32], torch.float16)  # contiguous
    _inp5 = _rand([1216, 8, 32], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v316fr_ln512_4854x512(arg517_1, arg518_1, mul_311):
    native_layer_norm_11 = torch.ops.aten.native_layer_norm.default(mul_311, [512], arg517_1, arg518_1, 1e-06)
    getitem_43 = native_layer_norm_11[0]
    return (getitem_43,)

def make_inputs_zj_v316fr_ln512_4854x512(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([512], torch.float16)  # contiguous
    _inp1 = _rand([512], torch.float16)  # contiguous
    _inp2 = _rand([4854, 512], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_v316fr_ln64_5184x64(arg1157_1, arg1158_1, empty_113):
    native_layer_norm_110 = torch.ops.aten.native_layer_norm.default(empty_113, [64], arg1157_1, arg1158_1, 1e-06)
    getitem_461 = native_layer_norm_110[0]
    return (getitem_461,)

def make_inputs_zj_v316fr_ln64_5184x64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([5184, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_v316fr_multi2ln_64_4854x8x64(arg569_1, arg570_1, arg571_1, arg572_1, view_265, view_266):
    native_layer_norm_20 = torch.ops.aten.native_layer_norm.default(view_265, [64], arg569_1, arg570_1, 1e-06)
    getitem_76 = native_layer_norm_20[0]
    native_layer_norm_21 = torch.ops.aten.native_layer_norm.default(view_266, [64], arg571_1, arg572_1, 1e-06)
    getitem_79 = native_layer_norm_21[0]
    return (getitem_76, getitem_79)

def make_inputs_zj_v316fr_multi2ln_64_4854x8x64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([4854, 8, 64], torch.float16)  # contiguous
    _inp5 = _rand([4854, 8, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v316fr_multi3ln_64_54x64x64(
    arg420_1, arg421_1, arg441_1, arg442_1, arg462_1, arg463_1, add_14, add_15, add_16
):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(add_14, [64], arg420_1, arg421_1, 1e-06)
    getitem = native_layer_norm[0]
    native_layer_norm_2 = torch.ops.aten.native_layer_norm.default(add_15, [64], arg441_1, arg442_1, 1e-06)
    getitem_6 = native_layer_norm_2[0]
    native_layer_norm_4 = torch.ops.aten.native_layer_norm.default(add_16, [64], arg462_1, arg463_1, 1e-06)
    getitem_12 = native_layer_norm_4[0]
    return (getitem, getitem_6, getitem_12)

def make_inputs_zj_v316fr_multi3ln_64_54x64x64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([64], torch.float16)  # contiguous
    _inp5 = _rand([64], torch.float16)  # contiguous
    _inp6 = _rand([54, 64, 64], torch.float16)  # contiguous
    _inp7 = _rand([54, 300, 64], torch.float16)  # contiguous
    _inp8 = _rand([54, 56, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8,)

def forward_zj_v316fr_multi3ln_64_54x64(
    arg428_1, arg429_1, arg449_1, arg450_1, arg470_1, arg471_1, squeeze, squeeze_1, squeeze_2
):
    native_layer_norm_1 = torch.ops.aten.native_layer_norm.default(squeeze, [64], arg428_1, arg429_1, 1e-06)
    getitem_3 = native_layer_norm_1[0]
    native_layer_norm_3 = torch.ops.aten.native_layer_norm.default(squeeze_1, [64], arg449_1, arg450_1, 1e-06)
    getitem_9 = native_layer_norm_3[0]
    native_layer_norm_5 = torch.ops.aten.native_layer_norm.default(squeeze_2, [64], arg470_1, arg471_1, 1e-06)
    getitem_15 = native_layer_norm_5[0]
    return (getitem_3, getitem_9, getitem_15)

def make_inputs_zj_v316fr_multi3ln_64_54x64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([64], torch.float16)  # contiguous
    _inp5 = _rand([64], torch.float16)  # contiguous
    _inp6 = _rand([54, 64], torch.float16)  # contiguous
    _inp7 = _rand([54, 64], torch.float16)  # contiguous
    _inp8 = _rand([54, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8,)

def forward_zj_djw_multi2ln_32_32(arg694_1, arg695_1, arg696_1, arg697_1, addmm_176, addmm_177):
    _target_device = arg694_1.device
    view_306 = torch.ops.aten.reshape.default(addmm_176, [-1, 8, 32])
    native_layer_norm_41 = torch.ops.aten.native_layer_norm.default(view_306, [32], arg694_1, arg695_1, 1e-06)
    getitem_161 = native_layer_norm_41[0]
    view_307 = torch.ops.aten.reshape.default(addmm_177, [-1, 8, 32])
    native_layer_norm_42 = torch.ops.aten.native_layer_norm.default(view_307, [32], arg696_1, arg697_1, 1e-06)
    getitem_164 = native_layer_norm_42[0]
    return (getitem_161, getitem_164,)

def make_inputs_zj_djw_multi2ln_32_32(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([32], torch.float16)  # contiguous
    _inp1 = _rand([32], torch.float16)  # contiguous
    _inp2 = _rand([32], torch.float16)  # contiguous
    _inp3 = _rand([32], torch.float16)  # contiguous
    _inp4 = _rand([400, 256], torch.float16)  # contiguous
    _inp5 = _rand([400, 256], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_djw_multi2ln_64_1(
    arg1_1, arg488_1, arg503_1, arg504_1, arg505_1, arg506_1, addmm_12, multi_slice_concat_default, addmm_86, addmm_83,
    multi_slice_concat_default_46, sym_size_int, indexed_slice_concat_default_11, indexed_slice_concat_default_12,
    mm_default_174, sum_112, empty_3, addmm_115, addmm_116, addmm_117
):
    _target_device = arg1_1.device
    view_194 = torch.ops.aten.reshape.default(multi_slice_concat_default, [15, 92, 64])
    sum_106 = torch.ops.aten.sum.dim_IntList(view_194, [0])
    cat_75 = torch.ops.aten.cat.default([multi_slice_concat_default_46, addmm_12, sum_106, addmm_86, addmm_83])
    cat_81 = torch.ops.aten.cat.default([indexed_slice_concat_default_11, addmm_12, sum_106, addmm_86, addmm_83], -1)
    cat_72 = torch.ops.aten.cat.default([indexed_slice_concat_default_12, addmm_83], 1)
    add_tensor_175 = torch.ops.aten.add.Tensor(arg488_1, mm_default_174)
    relu_46_replacement = torch.ops.aten.relu.default(add_tensor_175)
    view_254 = torch.ops.aten.reshape.default(relu_46_replacement, [-1, 512])
    convert_element_type_255 = torch.ops.prims.convert_element_type.default(arg1_1, torch.int32)
    cumsum_1 = torch.ops.aten.cumsum.default(convert_element_type_255, 0)
    constant_pad_nd_6 = torch.ops.aten.constant_pad_nd.default(cumsum_1, [1, 0], 0.0)
    cumsum = torch.ops.aten.cumsum.default(sum_112, 0)
    constant_pad_nd_5 = torch.ops.aten.constant_pad_nd.default(cumsum, [1, 0], 0.0)
    iota_1 = torch.ops.prims.iota.default(
        92, start=0, step=1, dtype=torch.int64, device=_target_device, requires_grad=False
    )
    add_34 = torch.ops.aten.add.Tensor(iota_1, 1)
    full_default = torch.ops.aten.full.default(
        [sym_size_int], 0, dtype=torch.int64, layout=torch.strided, device=_target_device, pin_memory=False
    )
    full_default_33 = torch.ops.aten.full.default(
        [92], 0, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False
    )
    full_24 = torch.ops.aten.full.default(
        [sym_size_int], 1, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False
    )
    view_256 = torch.ops.aten.reshape.default(addmm_115, [-1, 8, 64])
    native_layer_norm_8 = torch.ops.aten.native_layer_norm.default(view_256, [64], arg503_1, arg504_1, 1e-06)
    getitem_31 = native_layer_norm_8[0]
    view_257 = torch.ops.aten.reshape.default(addmm_116, [-1, 8, 64])
    native_layer_norm_9 = torch.ops.aten.native_layer_norm.default(view_257, [64], arg505_1, arg506_1, 1e-06)
    getitem_34 = native_layer_norm_9[0]
    convert_element_type_258 = torch.ops.prims.convert_element_type.default(empty_3, torch.int32)
    convert_element_type_259 = torch.ops.prims.convert_element_type.default(empty_3, torch.int32)
    add_39 = torch.ops.aten.add.Tensor(constant_pad_nd_6, constant_pad_nd_5)
    convert_element_type_260 = torch.ops.prims.convert_element_type.default(add_39, torch.int32)
    convert_element_type_261 = torch.ops.prims.convert_element_type.default(add_39, torch.int32)
    view_258 = torch.ops.aten.reshape.default(addmm_117, [-1, 8, 64])
    return (
        sum_106, cat_75, cat_81, cat_72, view_254, constant_pad_nd_6, constant_pad_nd_5, iota_1, add_34, full_default,
        full_default_33, full_24, getitem_31, getitem_34, convert_element_type_258, convert_element_type_259, add_39,
        convert_element_type_260, convert_element_type_261, view_258,
    )

def make_inputs_zj_djw_multi2ln_64_1(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([1], torch.int64)  # contiguous
    _inp1 = _rand([512], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([64], torch.float16)  # contiguous
    _inp5 = _rand([64], torch.float16)  # contiguous
    _inp6 = _rand([92, 64], torch.float16)  # contiguous
    _inp7 = _rand([1380, 64], torch.float16)  # contiguous
    _inp8 = _rand([92, 64], torch.float16)  # contiguous
    _inp9 = _rand([92, 64], torch.float16)  # contiguous
    _inp10 = _rand([2668, 64], torch.float16)  # contiguous
    _inp11 = 32  # Fixed output size
    _inp12 = _rand([92, 3072], torch.float16)  # contiguous
    _inp13 = _rand([92, 410], torch.float16)  # contiguous
    _inp14 = _rand([92, 512], torch.float16)  # contiguous
    _inp15 = _rand([1], torch.int64)  # contiguous
    _inp16 = _rand([124], torch.int64)  # contiguous
    _inp17 = _rand([124, 512], torch.float16)  # contiguous
    _inp18 = _rand([124, 512], torch.float16)  # contiguous
    _inp19 = _rand([124, 512], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13, _inp14,
        _inp15, _inp16, _inp17, _inp18, _inp19,
    )

def forward_zj_djw_multi2ln_64_1_1(
    arg1_1, arg503_1, arg504_1, arg505_1, arg506_1, sum_112, addmm_115, addmm_116, addmm_117
):
    _target_device = arg1_1.device
    convert_element_type_255 = torch.ops.prims.convert_element_type.default(arg1_1, torch.int32)
    cumsum_1 = torch.ops.aten.cumsum.default(convert_element_type_255, 0)
    constant_pad_nd_6 = torch.ops.aten.constant_pad_nd.default(cumsum_1, [1, 0], 0.0)
    cumsum = torch.ops.aten.cumsum.default(sum_112, 0)
    constant_pad_nd_5 = torch.ops.aten.constant_pad_nd.default(cumsum, [1, 0], 0.0)
    view_256 = torch.ops.aten.reshape.default(addmm_115, [-1, 8, 64])
    native_layer_norm_8 = torch.ops.aten.native_layer_norm.default(view_256, [64], arg503_1, arg504_1, 1e-06)
    getitem_31 = native_layer_norm_8[0]
    view_257 = torch.ops.aten.reshape.default(addmm_116, [-1, 8, 64])
    native_layer_norm_9 = torch.ops.aten.native_layer_norm.default(view_257, [64], arg505_1, arg506_1, 1e-06)
    getitem_34 = native_layer_norm_9[0]
    add_39 = torch.ops.aten.add.Tensor(constant_pad_nd_6, constant_pad_nd_5)
    convert_element_type_260 = torch.ops.prims.convert_element_type.default(add_39, torch.int32)
    convert_element_type_261 = torch.ops.prims.convert_element_type.default(add_39, torch.int32)
    view_258 = torch.ops.aten.reshape.default(addmm_117, [-1, 8, 64])
    return (
        constant_pad_nd_6, constant_pad_nd_5, getitem_31, getitem_34, add_39, convert_element_type_260,
        convert_element_type_261, view_258,
    )

def make_inputs_zj_djw_multi2ln_64_1_1(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([1], torch.int64)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([64], torch.float16)  # contiguous
    _inp5 = _rand([1], torch.int64)  # contiguous
    _inp6 = _rand([124, 512], torch.float16)  # contiguous
    _inp7 = _rand([124, 512], torch.float16)  # contiguous
    _inp8 = _rand([124, 512], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8,)

def forward_zj_djw_multi3ln_64_6505(
    arg325_1, arg418_1, arg420_1, arg421_1, arg439_1, arg441_1, arg442_1, arg460_1, arg462_1, arg463_1, bmm,
    mm_default_254, cat_56_1, bmm_1, mm_default_186, bmm_2, mm_default_180, mm_default_38
):
    _target_device = arg325_1.device
    add_tensor_258 = torch.ops.aten.add.Tensor(arg418_1, mm_default_254)
    unsqueeze = torch.ops.aten.unsqueeze.default(add_tensor_258, 1)
    add_14 = torch.ops.aten.add.Tensor(bmm, unsqueeze)
    native_layer_norm = torch.ops.aten.native_layer_norm.default(add_14, [64], arg420_1, arg421_1, 1e-06)
    getitem = native_layer_norm[0]
    add_tensor_189 = torch.ops.aten.add.Tensor(arg439_1, mm_default_186)
    unsqueeze_4 = torch.ops.aten.unsqueeze.default(add_tensor_189, 1)
    add_15 = torch.ops.aten.add.Tensor(bmm_1, unsqueeze_4)
    native_layer_norm_2 = torch.ops.aten.native_layer_norm.default(add_15, [64], arg441_1, arg442_1, 1e-06)
    getitem_6 = native_layer_norm_2[0]
    add_tensor_182 = torch.ops.aten.add.Tensor(arg460_1, mm_default_180)
    unsqueeze_8 = torch.ops.aten.unsqueeze.default(add_tensor_182, 1)
    add_16 = torch.ops.aten.add.Tensor(bmm_2, unsqueeze_8)
    native_layer_norm_4 = torch.ops.aten.native_layer_norm.default(add_16, [64], arg462_1, arg463_1, 1e-06)
    getitem_12 = native_layer_norm_4[0]
    add_tensor_39 = torch.ops.aten.add.Tensor(arg325_1, mm_default_38)
    div_69 = torch.ops.aten.div.Tensor(add_tensor_39, 2.0)
    tanh = torch.ops.aten.tanh.default(div_69)
    mul_67 = torch.ops.aten.mul.Tensor(tanh, 2.0)
    mul_68 = torch.ops.aten.mul.Tensor(cat_56_1, mul_67)
    add = torch.ops.aten.add.Tensor(mul_68, cat_56_1)
    div_70 = torch.ops.aten.div.Tensor(add, 15.0)
    tanh_1 = torch.ops.aten.tanh.default(div_70)
    mul_69 = torch.ops.aten.mul.Tensor(tanh_1, 15.0)
    return (getitem, getitem_6, getitem_12, mul_69,)

def make_inputs_zj_djw_multi3ln_64_6505(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([6505], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([64], torch.float16)  # contiguous
    _inp5 = _rand([64], torch.float16)  # contiguous
    _inp6 = _rand([64], torch.float16)  # contiguous
    _inp7 = _rand([64], torch.float16)  # contiguous
    _inp8 = _rand([64], torch.float16)  # contiguous
    _inp9 = _rand([64], torch.float16)  # contiguous
    _inp10 = _rand([92, 64, 64], torch.float16)  # contiguous
    _inp11 = _rand([92, 64], torch.float16)  # contiguous
    _inp12 = _rand([92, 6505], torch.float16)  # contiguous
    _inp13 = _rand([92, 300, 64], torch.float16)  # contiguous
    _inp14 = _rand([92, 64], torch.float16)  # contiguous
    _inp15 = _rand([92, 56, 64], torch.float16)  # contiguous
    _inp16 = _rand([92, 64], torch.float16)  # contiguous
    _inp17 = _rand([92, 6505], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13, _inp14,
        _inp15, _inp16, _inp17,
    )

def forward_zj_djw_multi2ln_64_64(
    arg1062_1, arg1063_1, arg1064_1, arg1065_1, cumsum_18, empty_93, addmm_295, addmm_296, addmm_297, sym_size_int_138,
    cat_103, cumsum_20
):
    _target_device = arg1062_1.device
    iota_1 = torch.ops.prims.iota.default(
        92, start=0, step=1, dtype=torch.int64, device=_target_device, requires_grad=False
    )
    iota_24 = torch.ops.prims.iota.default(
        93, start=0, step=1, dtype=torch.int64, device=_target_device, requires_grad=False
    )
    mul_3459 = torch.ops.aten.mul.Tensor(iota_24, 4)
    constant_pad_nd_23 = torch.ops.aten.constant_pad_nd.default(cumsum_18, [1, 0], 0.0)
    add_2792 = torch.ops.aten.add.Tensor(mul_3459, constant_pad_nd_23)
    view_421 = torch.ops.aten.reshape.default(addmm_295, [-1, 4, 64])
    native_layer_norm_98 = torch.ops.aten.native_layer_norm.default(view_421, [64], arg1062_1, arg1063_1, 1e-06)
    getitem_404 = native_layer_norm_98[0]
    view_422 = torch.ops.aten.reshape.default(addmm_296, [-1, 4, 64])
    native_layer_norm_99 = torch.ops.aten.native_layer_norm.default(view_422, [64], arg1064_1, arg1065_1, 1e-06)
    getitem_407 = native_layer_norm_99[0]
    convert_element_type_426 = torch.ops.prims.convert_element_type.default(empty_93, torch.int32)
    convert_element_type_427 = torch.ops.prims.convert_element_type.default(empty_93, torch.int32)
    convert_element_type_428 = torch.ops.prims.convert_element_type.default(add_2792, torch.int32)
    convert_element_type_429 = torch.ops.prims.convert_element_type.default(add_2792, torch.int32)
    view_423 = torch.ops.aten.reshape.default(addmm_297, [-1, 4, 64])
    view_442 = torch.ops.aten.reshape.default(cat_103, [-1, 128])
    mul_3810 = torch.ops.aten.mul.Tensor(iota_24, 4)
    constant_pad_nd_25 = torch.ops.aten.constant_pad_nd.default(cumsum_20, [1, 0], 0.0)
    add_3088 = torch.ops.aten.add.Tensor(iota_1, 1)
    view_441 = torch.ops.aten.reshape.default(add_3088, [92, 1])
    repeat_33 = torch.ops.aten.repeat.default(view_441, [1, 4])
    view_443 = torch.ops.aten.reshape.default(repeat_33, [368])
    full_default_7 = torch.ops.aten.full.default(
        [sym_size_int_138], 0, dtype=torch.int64, layout=torch.strided, device=_target_device, pin_memory=False
    )
    full_default_61 = torch.ops.aten.full.default(
        [368], 0, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False
    )
    full_62 = torch.ops.aten.full.default(
        [sym_size_int_138], 1, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False
    )
    return (
        iota_1, iota_24, mul_3459, constant_pad_nd_23, add_2792, getitem_404, getitem_407, convert_element_type_426,
        convert_element_type_427, convert_element_type_428, convert_element_type_429, view_423, view_442, mul_3810,
        constant_pad_nd_25, view_443, full_default_7, full_default_61, full_62,
    )

def make_inputs_zj_djw_multi2ln_64_64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([92], torch.int64)  # contiguous
    _inp5 = _rand([400], torch.int64)  # contiguous
    _inp6 = _rand([400, 256], torch.float16)  # contiguous
    _inp7 = _rand([400, 256], torch.float16)  # contiguous
    _inp8 = _rand([400, 256], torch.float16)  # contiguous
    _inp9 = 32  # Fixed output size
    _inp10 = _rand([92, 4, 128], torch.float16)  # contiguous
    _inp11 = _rand([92], torch.int64)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11,)

def forward_zj_djw_ln256_256(arg743_1, arg744_1, arg745_1, mul_1749, mm_default_133):
    _target_device = arg743_1.device
    add_tensor_134 = torch.ops.aten.add.Tensor(arg743_1, mm_default_133)
    add_1397 = torch.ops.aten.add.Tensor(add_tensor_134, mul_1749)
    div_104 = torch.ops.aten.div.Tensor(add_1397, 50)
    tanh_35 = torch.ops.aten.tanh.default(div_104)
    mul_1850 = torch.ops.aten.mul.Tensor(50, tanh_35)
    native_layer_norm_51 = torch.ops.aten.native_layer_norm.default(mul_1850, [256], arg744_1, arg745_1, 1e-06)
    getitem_200 = native_layer_norm_51[0]
    return (mul_1850, getitem_200,)

def make_inputs_zj_djw_ln256_256(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([256], torch.float16)  # contiguous
    _inp1 = _rand([256], torch.float16)  # contiguous
    _inp2 = _rand([256], torch.float16)  # contiguous
    _inp3 = _rand([400, 256], torch.float16)  # contiguous
    _inp4 = _rand([400, 256], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4,)

def forward_zj_djw_ln256_u3_368x256(
    arg530_1, arg538_1, arg686_1, arg687_1, mul_311, mm_default_169, mm_default_166, mul_1437
):
    _target_device = arg530_1.device
    add_tensor_170 = torch.ops.aten.add.Tensor(arg530_1, mm_default_169)
    add_254 = torch.ops.aten.add.Tensor(add_tensor_170, mul_311)
    div_86 = torch.ops.aten.div.Tensor(add_254, 50)
    tanh_17 = torch.ops.aten.tanh.default(div_86)
    mul_412 = torch.ops.aten.mul.Tensor(50, tanh_17)
    add_tensor_167 = torch.ops.aten.add.Tensor(arg538_1, mm_default_166)
    add_291 = torch.ops.aten.add.Tensor(add_tensor_167, mul_412)
    div_87 = torch.ops.aten.div.Tensor(add_291, 50)
    tanh_18 = torch.ops.aten.tanh.default(div_87)
    mul_467 = torch.ops.aten.mul.Tensor(50, tanh_18)
    native_layer_norm_40 = torch.ops.aten.native_layer_norm.default(mul_1437, [256], arg686_1, arg687_1, 1e-06)
    getitem_158 = native_layer_norm_40[0]
    return (mul_412, mul_467, getitem_158,)

def make_inputs_zj_djw_ln256_u3_368x256(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([512], torch.float16)  # contiguous
    _inp1 = _rand([512], torch.float16)  # contiguous
    _inp2 = _rand([256], torch.float16)  # contiguous
    _inp3 = _rand([256], torch.float16)  # contiguous
    _inp4 = _rand([124, 512], torch.float16)  # contiguous
    _inp5 = _rand([124, 512], torch.float16)  # contiguous
    _inp6 = _rand([124, 512], torch.float16)  # contiguous
    _inp7 = _rand([400, 256], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7,)

def forward_zj_djw_multi5ln_32_32(
    arg650_1, arg651_1, arg652_1, arg653_1, arg797_1, arg798_1, arg799_1, arg800_1, arg858_1, arg859_1, addmm_162,
    addmm_163, addmm_209, addmm_210, addmm_229
):
    _target_device = arg650_1.device
    view_296 = torch.ops.aten.reshape.default(addmm_162, [-1, 8, 32])
    native_layer_norm_33 = torch.ops.aten.native_layer_norm.default(view_296, [32], arg650_1, arg651_1, 1e-06)
    getitem_131 = native_layer_norm_33[0]
    view_297 = torch.ops.aten.reshape.default(addmm_163, [-1, 8, 32])
    native_layer_norm_34 = torch.ops.aten.native_layer_norm.default(view_297, [32], arg652_1, arg653_1, 1e-06)
    getitem_134 = native_layer_norm_34[0]
    view_336 = torch.ops.aten.reshape.default(addmm_209, [-1, 4, 64])
    native_layer_norm_58 = torch.ops.aten.native_layer_norm.default(view_336, [64], arg797_1, arg798_1, 1e-06)
    getitem_231 = native_layer_norm_58[0]
    view_337 = torch.ops.aten.reshape.default(addmm_210, [-1, 4, 64])
    native_layer_norm_59 = torch.ops.aten.native_layer_norm.default(view_337, [64], arg799_1, arg800_1, 1e-06)
    getitem_234 = native_layer_norm_59[0]
    view_354 = torch.ops.aten.reshape.default(addmm_229, [-1, 1, 128])
    native_layer_norm_67 = torch.ops.aten.native_layer_norm.default(view_354, [128], arg858_1, arg859_1, 1e-06)
    getitem_269 = native_layer_norm_67[0]
    return (getitem_131, getitem_134, getitem_231, getitem_234, getitem_269,)

def make_inputs_zj_djw_multi5ln_32_32(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([32], torch.float16)  # contiguous
    _inp1 = _rand([32], torch.float16)  # contiguous
    _inp2 = _rand([32], torch.float16)  # contiguous
    _inp3 = _rand([32], torch.float16)  # contiguous
    _inp4 = _rand([64], torch.float16)  # contiguous
    _inp5 = _rand([64], torch.float16)  # contiguous
    _inp6 = _rand([64], torch.float16)  # contiguous
    _inp7 = _rand([64], torch.float16)  # contiguous
    _inp8 = _rand([128], torch.float16)  # contiguous
    _inp9 = _rand([128], torch.float16)  # contiguous
    _inp10 = _rand([400, 256], torch.float16)  # contiguous
    _inp11 = _rand([400, 256], torch.float16)  # contiguous
    _inp12 = _rand([400, 256], torch.float16)  # contiguous
    _inp13 = _rand([400, 256], torch.float16)  # contiguous
    _inp14 = _rand([400, 128], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13, _inp14,
    )

def forward_zj_djw_ln512_u0_92x512(arg605_1, arg606_1, mul_935):
    _target_device = arg605_1.device
    native_layer_norm_27 = torch.ops.aten.native_layer_norm.default(mul_935, [512], arg605_1, arg606_1, 1e-06)
    getitem_103 = native_layer_norm_27[0]
    return (getitem_103,)

def make_inputs_zj_djw_ln512_u0_92x512(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([512], torch.float16)  # contiguous
    _inp1 = _rand([512], torch.float16)  # contiguous
    _inp2 = _rand([124, 512], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_djw_ln64_u24_368x64(arg1157_1, arg1158_1, empty_113):
    _target_device = arg1157_1.device
    native_layer_norm_110 = torch.ops.aten.native_layer_norm.default(empty_113, [64], arg1157_1, arg1158_1, 1e-06)
    getitem_461 = native_layer_norm_110[0]
    return (getitem_461,)

def make_inputs_zj_djw_ln64_u24_368x64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([400, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_djw_ln256_u3_368x256_1(arg752_1, arg753_1, mul_1905):
    _target_device = arg752_1.device
    native_layer_norm_52 = torch.ops.aten.native_layer_norm.default(mul_1905, [256], arg752_1, arg753_1, 1e-06)
    getitem_203 = native_layer_norm_52[0]
    return (getitem_203,)

def make_inputs_zj_djw_ln256_u3_368x256_1(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([256], torch.float16)  # contiguous
    _inp1 = _rand([256], torch.float16)  # contiguous
    _inp2 = _rand([400, 256], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_djw_multi3ln_64_64(
    arg428_1, arg429_1, arg449_1, arg450_1, arg470_1, arg471_1, arg486_1, arg639_1, arg786_1, arg845_1, arg906_1,
    sum_108, sum_109, sum_110, cat_82, cat_84, cat_86, cat_88, cat_90
):
    _target_device = arg428_1.device
    convert_element_type_242 = torch.ops.prims.convert_element_type.default(sum_108, torch.float16)
    squeeze = torch.ops.aten.squeeze.dim(convert_element_type_242, 1)
    native_layer_norm_1 = torch.ops.aten.native_layer_norm.default(squeeze, [64], arg428_1, arg429_1, 1e-06)
    getitem_3 = native_layer_norm_1[0]
    convert_element_type_247 = torch.ops.prims.convert_element_type.default(sum_109, torch.float16)
    squeeze_1 = torch.ops.aten.squeeze.dim(convert_element_type_247, 1)
    native_layer_norm_3 = torch.ops.aten.native_layer_norm.default(squeeze_1, [64], arg449_1, arg450_1, 1e-06)
    getitem_9 = native_layer_norm_3[0]
    convert_element_type_252 = torch.ops.prims.convert_element_type.default(sum_110, torch.float16)
    squeeze_2 = torch.ops.aten.squeeze.dim(convert_element_type_252, 1)
    native_layer_norm_5 = torch.ops.aten.native_layer_norm.default(squeeze_2, [64], arg470_1, arg471_1, 1e-06)
    getitem_15 = native_layer_norm_5[0]
    unsqueeze_13 = torch.ops.aten.unsqueeze.default(cat_82, 1)
    repeat_3 = torch.ops.aten.repeat.default(arg486_1, [92, 1, 1])
    cat_83 = torch.ops.aten.cat.default([unsqueeze_13, repeat_3], -1)
    view_288 = torch.ops.aten.reshape.default(cat_84, [-1, 3, 256])
    repeat_7 = torch.ops.aten.repeat.default(arg639_1, [92, 1, 1])
    cat_85 = torch.ops.aten.cat.default([view_288, repeat_7], 1)
    view_328 = torch.ops.aten.reshape.default(cat_86, [-1, 3, 256])
    repeat_11 = torch.ops.aten.repeat.default(arg786_1, [92, 1, 1])
    cat_87 = torch.ops.aten.cat.default([view_328, repeat_11], 1)
    view_348 = torch.ops.aten.reshape.default(cat_88, [-1, 3, 128])
    repeat_15 = torch.ops.aten.repeat.default(arg845_1, [92, 1, 1])
    cat_89 = torch.ops.aten.cat.default([view_348, repeat_15], 1)
    view_366 = torch.ops.aten.reshape.default(cat_90, [-1, 3, 256])
    repeat_19 = torch.ops.aten.repeat.default(arg906_1, [92, 1, 1])
    cat_91 = torch.ops.aten.cat.default([view_366, repeat_19], 1)
    return (getitem_3, getitem_9, getitem_15, cat_83, cat_85, cat_87, cat_89, cat_91,)

def make_inputs_zj_djw_multi3ln_64_64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([64], torch.float16)  # contiguous
    _inp5 = _rand([64], torch.float16)  # contiguous
    _inp6 = _rand([1, 1, 512], torch.float16)  # contiguous
    _inp7 = _rand([1, 1, 256], torch.float16)  # contiguous
    _inp8 = _rand([1, 1, 256], torch.float16)  # contiguous
    _inp9 = _rand([1, 1, 128], torch.float16)  # contiguous
    _inp10 = _rand([1, 1, 256], torch.float16)  # contiguous
    _inp11 = _rand([92, 1, 64], torch.float32)  # contiguous
    _inp12 = _rand([92, 1, 64], torch.float32)  # contiguous
    _inp13 = _rand([92, 1, 64], torch.float32)  # contiguous
    _inp14 = _rand([92, 1536], torch.float16)  # contiguous
    _inp15 = _rand([92, 768], torch.float16)  # contiguous
    _inp16 = _rand([92, 768], torch.float16)  # contiguous
    _inp17 = _rand([92, 384], torch.float16)  # contiguous
    _inp18 = _rand([92, 768], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13, _inp14,
        _inp15, _inp16, _inp17, _inp18,
    )

def forward_zj_djw_multi3ln_32_32(
    arg1110_1, arg1111_1, arg1167_1, arg1168_1, arg1169_1, arg1170_1, addmm_310, addmm_328, addmm_329
):
    _target_device = arg1110_1.device
    view_445 = torch.ops.aten.reshape.default(addmm_310, [-1, 4, 32])
    native_layer_norm_104 = torch.ops.aten.native_layer_norm.default(view_445, [32], arg1110_1, arg1111_1, 1e-06)
    getitem_432 = native_layer_norm_104[0]
    view_463 = torch.ops.aten.reshape.default(addmm_328, [-1, 1, 64])
    native_layer_norm_112 = torch.ops.aten.native_layer_norm.default(view_463, [64], arg1167_1, arg1168_1, 1e-06)
    getitem_467 = native_layer_norm_112[0]
    view_464 = torch.ops.aten.reshape.default(addmm_329, [-1, 1, 64])
    native_layer_norm_113 = torch.ops.aten.native_layer_norm.default(view_464, [64], arg1169_1, arg1170_1, 1e-06)
    getitem_470 = native_layer_norm_113[0]
    return (getitem_432, getitem_467, getitem_470,)

def make_inputs_zj_djw_multi3ln_32_32(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([32], torch.float16)  # contiguous
    _inp1 = _rand([32], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([64], torch.float16)  # contiguous
    _inp5 = _rand([64], torch.float16)  # contiguous
    _inp6 = _rand([400, 128], torch.float16)  # contiguous
    _inp7 = _rand([400, 64], torch.float16)  # contiguous
    _inp8 = _rand([400, 64], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8,)

def forward_zj_djw_multi2ln_512_512(
    arg552_1, arg553_1, arg554_1, arg699_1, arg700_1, arg701_1, mul_467, mm_default_165, mul_1437, mm_default_141
):
    _target_device = arg552_1.device
    add_tensor_166 = torch.ops.aten.add.Tensor(arg552_1, mm_default_165)
    add_375 = torch.ops.aten.add.Tensor(add_tensor_166, mul_467)
    div_88 = torch.ops.aten.div.Tensor(add_375, 50)
    tanh_19 = torch.ops.aten.tanh.default(div_88)
    mul_568 = torch.ops.aten.mul.Tensor(50, tanh_19)
    native_layer_norm_18 = torch.ops.aten.native_layer_norm.default(mul_568, [512], arg553_1, arg554_1, 1e-06)
    getitem_70 = native_layer_norm_18[0]
    add_tensor_142 = torch.ops.aten.add.Tensor(arg699_1, mm_default_141)
    add_1155 = torch.ops.aten.add.Tensor(add_tensor_142, mul_1437)
    div_100 = torch.ops.aten.div.Tensor(add_1155, 50)
    tanh_31 = torch.ops.aten.tanh.default(div_100)
    mul_1538 = torch.ops.aten.mul.Tensor(50, tanh_31)
    native_layer_norm_43 = torch.ops.aten.native_layer_norm.default(mul_1538, [256], arg700_1, arg701_1, 1e-06)
    getitem_170 = native_layer_norm_43[0]
    return (mul_568, getitem_70, mul_1538, getitem_170,)

def make_inputs_zj_djw_multi2ln_512_512(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([512], torch.float16)  # contiguous
    _inp1 = _rand([512], torch.float16)  # contiguous
    _inp2 = _rand([512], torch.float16)  # contiguous
    _inp3 = _rand([256], torch.float16)  # contiguous
    _inp4 = _rand([256], torch.float16)  # contiguous
    _inp5 = _rand([256], torch.float16)  # contiguous
    _inp6 = _rand([124, 512], torch.float16)  # contiguous
    _inp7 = _rand([124, 512], torch.float16)  # contiguous
    _inp8 = _rand([400, 256], torch.float16)  # contiguous
    _inp9 = _rand([400, 256], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9,)

def forward_zj_djw_multi4ln_32_32(
    arg1108_1, arg1109_1, arg1110_1, arg1111_1, arg1130_1, arg1131_1, arg1132_1, arg1133_1, sym_size_int_138, cumsum_20,
    empty_104, addmm_309, addmm_310, addmm_311, addmm_316, addmm_317, addmm_318
):
    _target_device = arg1108_1.device
    iota_1 = torch.ops.prims.iota.default(
        92, start=0, step=1, dtype=torch.int64, device=_target_device, requires_grad=False
    )
    iota_24 = torch.ops.prims.iota.default(
        93, start=0, step=1, dtype=torch.int64, device=_target_device, requires_grad=False
    )
    mul_3810 = torch.ops.aten.mul.Tensor(iota_24, 4)
    constant_pad_nd_25 = torch.ops.aten.constant_pad_nd.default(cumsum_20, [1, 0], 0.0)
    add_3088 = torch.ops.aten.add.Tensor(iota_1, 1)
    view_441 = torch.ops.aten.reshape.default(add_3088, [92, 1])
    repeat_33 = torch.ops.aten.repeat.default(view_441, [1, 4])
    view_443 = torch.ops.aten.reshape.default(repeat_33, [368])
    full_default_7 = torch.ops.aten.full.default(
        [sym_size_int_138], 0, dtype=torch.int64, layout=torch.strided, device=_target_device, pin_memory=False
    )
    full_default_61 = torch.ops.aten.full.default(
        [368], 0, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False
    )
    full_62 = torch.ops.aten.full.default(
        [sym_size_int_138], 1, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False
    )
    view_444 = torch.ops.aten.reshape.default(addmm_309, [-1, 4, 32])
    native_layer_norm_103 = torch.ops.aten.native_layer_norm.default(view_444, [32], arg1108_1, arg1109_1, 1e-06)
    getitem_429 = native_layer_norm_103[0]
    view_445 = torch.ops.aten.reshape.default(addmm_310, [-1, 4, 32])
    native_layer_norm_104 = torch.ops.aten.native_layer_norm.default(view_445, [32], arg1110_1, arg1111_1, 1e-06)
    getitem_432 = native_layer_norm_104[0]
    convert_element_type_443 = torch.ops.prims.convert_element_type.default(empty_104, torch.int32)
    convert_element_type_444 = torch.ops.prims.convert_element_type.default(empty_104, torch.int32)
    add_3093 = torch.ops.aten.add.Tensor(mul_3810, constant_pad_nd_25)
    convert_element_type_445 = torch.ops.prims.convert_element_type.default(add_3093, torch.int32)
    convert_element_type_446 = torch.ops.prims.convert_element_type.default(add_3093, torch.int32)
    view_446 = torch.ops.aten.reshape.default(addmm_311, [-1, 4, 32])
    view_449 = torch.ops.aten.reshape.default(addmm_316, [-1, 4, 32])
    native_layer_norm_107 = torch.ops.aten.native_layer_norm.default(view_449, [32], arg1130_1, arg1131_1, 1e-06)
    getitem_444 = native_layer_norm_107[0]
    view_450 = torch.ops.aten.reshape.default(addmm_317, [-1, 4, 32])
    native_layer_norm_108 = torch.ops.aten.native_layer_norm.default(view_450, [32], arg1132_1, arg1133_1, 1e-06)
    getitem_447 = native_layer_norm_108[0]
    convert_element_type_449 = torch.ops.prims.convert_element_type.default(empty_104, torch.int32)
    convert_element_type_450 = torch.ops.prims.convert_element_type.default(empty_104, torch.int32)
    convert_element_type_451 = torch.ops.prims.convert_element_type.default(add_3093, torch.int32)
    convert_element_type_452 = torch.ops.prims.convert_element_type.default(add_3093, torch.int32)
    view_451 = torch.ops.aten.reshape.default(addmm_318, [-1, 4, 32])
    return (
        iota_1, iota_24, mul_3810, constant_pad_nd_25, view_443, full_default_7, full_default_61, full_62, getitem_429,
        getitem_432, convert_element_type_443, convert_element_type_444, add_3093, convert_element_type_445,
        convert_element_type_446, view_446, getitem_444, getitem_447, convert_element_type_449,
        convert_element_type_450, convert_element_type_451, convert_element_type_452, view_451,
    )

def make_inputs_zj_djw_multi4ln_32_32(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([32], torch.float16)  # contiguous
    _inp1 = _rand([32], torch.float16)  # contiguous
    _inp2 = _rand([32], torch.float16)  # contiguous
    _inp3 = _rand([32], torch.float16)  # contiguous
    _inp4 = _rand([32], torch.float16)  # contiguous
    _inp5 = _rand([32], torch.float16)  # contiguous
    _inp6 = _rand([32], torch.float16)  # contiguous
    _inp7 = _rand([32], torch.float16)  # contiguous
    _inp8 = 32  # Fixed output size
    _inp9 = _rand([92], torch.int64)  # contiguous
    _inp10 = _rand([400], torch.int64)  # contiguous
    _inp11 = _rand([400, 128], torch.float16)  # contiguous
    _inp12 = _rand([400, 128], torch.float16)  # contiguous
    _inp13 = _rand([400, 128], torch.float16)  # contiguous
    _inp14 = _rand([400, 128], torch.float16)  # contiguous
    _inp15 = _rand([400, 128], torch.float16)  # contiguous
    _inp16 = _rand([400, 128], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13, _inp14,
        _inp15, _inp16,
    )

def forward_zj_djw_multi4ln_64_64(
    arg1167_1, arg1168_1, arg1169_1, arg1170_1, arg1189_1, arg1190_1, arg1191_1, arg1192_1, sym_size_int_152, cumsum_22,
    empty_115, addmm_328, addmm_329, addmm_330, addmm_335, addmm_336, addmm_337
):
    _target_device = arg1167_1.device
    iota_24 = torch.ops.prims.iota.default(
        93, start=0, step=1, dtype=torch.int64, device=_target_device, requires_grad=False
    )
    mul_4156 = torch.ops.aten.mul.Tensor(iota_24, 4)
    constant_pad_nd_27 = torch.ops.aten.constant_pad_nd.default(cumsum_22, [1, 0], 0.0)
    full_default_76 = torch.ops.aten.full.default(
        [368], 0, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False
    )
    full_75 = torch.ops.aten.full.default(
        [sym_size_int_152], 1, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False
    )
    view_463 = torch.ops.aten.reshape.default(addmm_328, [-1, 1, 64])
    native_layer_norm_112 = torch.ops.aten.native_layer_norm.default(view_463, [64], arg1167_1, arg1168_1, 1e-06)
    getitem_467 = native_layer_norm_112[0]
    view_464 = torch.ops.aten.reshape.default(addmm_329, [-1, 1, 64])
    native_layer_norm_113 = torch.ops.aten.native_layer_norm.default(view_464, [64], arg1169_1, arg1170_1, 1e-06)
    getitem_470 = native_layer_norm_113[0]
    convert_element_type_463 = torch.ops.prims.convert_element_type.default(empty_115, torch.int32)
    convert_element_type_464 = torch.ops.prims.convert_element_type.default(empty_115, torch.int32)
    add_3389 = torch.ops.aten.add.Tensor(mul_4156, constant_pad_nd_27)
    convert_element_type_465 = torch.ops.prims.convert_element_type.default(add_3389, torch.int32)
    convert_element_type_466 = torch.ops.prims.convert_element_type.default(add_3389, torch.int32)
    view_465 = torch.ops.aten.reshape.default(addmm_330, [-1, 1, 64])
    view_468 = torch.ops.aten.reshape.default(addmm_335, [-1, 1, 64])
    native_layer_norm_116 = torch.ops.aten.native_layer_norm.default(view_468, [64], arg1189_1, arg1190_1, 1e-06)
    getitem_482 = native_layer_norm_116[0]
    view_469 = torch.ops.aten.reshape.default(addmm_336, [-1, 1, 64])
    native_layer_norm_117 = torch.ops.aten.native_layer_norm.default(view_469, [64], arg1191_1, arg1192_1, 1e-06)
    getitem_485 = native_layer_norm_117[0]
    convert_element_type_469 = torch.ops.prims.convert_element_type.default(empty_115, torch.int32)
    convert_element_type_470 = torch.ops.prims.convert_element_type.default(empty_115, torch.int32)
    convert_element_type_471 = torch.ops.prims.convert_element_type.default(add_3389, torch.int32)
    convert_element_type_472 = torch.ops.prims.convert_element_type.default(add_3389, torch.int32)
    view_470 = torch.ops.aten.reshape.default(addmm_337, [-1, 1, 64])
    return (
        iota_24, mul_4156, constant_pad_nd_27, full_default_76, full_75, getitem_467, getitem_470,
        convert_element_type_463, convert_element_type_464, add_3389, convert_element_type_465,
        convert_element_type_466, view_465, getitem_482, getitem_485, convert_element_type_469,
        convert_element_type_470, convert_element_type_471, convert_element_type_472, view_470,
    )

def make_inputs_zj_djw_multi4ln_64_64(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([64], torch.float16)  # contiguous
    _inp5 = _rand([64], torch.float16)  # contiguous
    _inp6 = _rand([64], torch.float16)  # contiguous
    _inp7 = _rand([64], torch.float16)  # contiguous
    _inp8 = 32  # Fixed output size
    _inp9 = _rand([92], torch.int64)  # contiguous
    _inp10 = _rand([400], torch.int64)  # contiguous
    _inp11 = _rand([400, 64], torch.float16)  # contiguous
    _inp12 = _rand([400, 64], torch.float16)  # contiguous
    _inp13 = _rand([400, 64], torch.float16)  # contiguous
    _inp14 = _rand([400, 64], torch.float16)  # contiguous
    _inp15 = _rand([400, 64], torch.float16)  # contiguous
    _inp16 = _rand([400, 64], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13, _inp14,
        _inp15, _inp16,
    )

def forward_zj_djw_multi2ln_512_u0_92x512(arg539_1, arg540_1, arg686_1, arg687_1, mul_467, mul_1437):
    _target_device = arg539_1.device
    native_layer_norm_15 = torch.ops.aten.native_layer_norm.default(mul_467, [512], arg539_1, arg540_1, 1e-06)
    getitem_58 = native_layer_norm_15[0]
    native_layer_norm_40 = torch.ops.aten.native_layer_norm.default(mul_1437, [256], arg686_1, arg687_1, 1e-06)
    getitem_158 = native_layer_norm_40[0]
    return (getitem_58, getitem_158,)

def make_inputs_zj_djw_multi2ln_512_u0_92x512(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([512], torch.float16)  # contiguous
    _inp1 = _rand([512], torch.float16)  # contiguous
    _inp2 = _rand([256], torch.float16)  # contiguous
    _inp3 = _rand([256], torch.float16)  # contiguous
    _inp4 = _rand([124, 512], torch.float16)  # contiguous
    _inp5 = _rand([400, 256], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_djw_multi3ln_64_64_1(
    arg428_1, arg429_1, arg449_1, arg450_1, arg470_1, arg471_1, cat_70, cat_71, sum_108, sum_109, sum_110, cat_72,
    cat_110, mul_91
):
    _target_device = arg428_1.device
    convert_element_type_242 = torch.ops.prims.convert_element_type.default(sum_108, torch.float16)
    squeeze = torch.ops.aten.squeeze.dim(convert_element_type_242, 1)
    native_layer_norm_1 = torch.ops.aten.native_layer_norm.default(squeeze, [64], arg428_1, arg429_1, 1e-06)
    getitem_3 = native_layer_norm_1[0]
    convert_element_type_247 = torch.ops.prims.convert_element_type.default(sum_109, torch.float16)
    squeeze_1 = torch.ops.aten.squeeze.dim(convert_element_type_247, 1)
    native_layer_norm_3 = torch.ops.aten.native_layer_norm.default(squeeze_1, [64], arg449_1, arg450_1, 1e-06)
    getitem_9 = native_layer_norm_3[0]
    convert_element_type_252 = torch.ops.prims.convert_element_type.default(sum_110, torch.float16)
    squeeze_2 = torch.ops.aten.squeeze.dim(convert_element_type_252, 1)
    native_layer_norm_5 = torch.ops.aten.native_layer_norm.default(squeeze_2, [64], arg470_1, arg471_1, 1e-06)
    getitem_15 = native_layer_norm_5[0]
    cat_112 = torch.ops.aten.cat.default([cat_70, cat_71, cat_72, getitem_3, getitem_15, getitem_9, cat_110, mul_91], 1)
    return (getitem_3, getitem_9, getitem_15, cat_112,)

def make_inputs_zj_djw_multi3ln_64_64_1(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([64], torch.float16)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([64], torch.float16)  # contiguous
    _inp5 = _rand([64], torch.float16)  # contiguous
    _inp6 = _rand([92, 3224], torch.float16)  # contiguous
    _inp7 = _rand([92, 1152], torch.float16)  # contiguous
    _inp8 = _rand([92, 1, 64], torch.float32)  # contiguous
    _inp9 = _rand([92, 1, 64], torch.float32)  # contiguous
    _inp10 = _rand([92, 1, 64], torch.float32)  # contiguous
    _inp11 = _rand([92, 474], torch.float16)  # contiguous
    _inp12 = _rand([92, 6400], torch.float16)  # contiguous
    _inp13 = _rand([92, 256], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13,)

def forward_zj_djw_multi4ln_64_1(
    arg1_1, arg547_1, arg548_1, arg549_1, arg550_1, arg694_1, arg695_1, arg696_1, arg697_1, addmm_129, addmm_130,
    sum_115, addmm_176, addmm_177, addmm_178
):
    _target_device = arg1_1.device
    view_266 = torch.ops.aten.reshape.default(addmm_129, [-1, 8, 64])
    native_layer_norm_16 = torch.ops.aten.native_layer_norm.default(view_266, [64], arg547_1, arg548_1, 1e-06)
    getitem_61 = native_layer_norm_16[0]
    view_267 = torch.ops.aten.reshape.default(addmm_130, [-1, 8, 64])
    native_layer_norm_17 = torch.ops.aten.native_layer_norm.default(view_267, [64], arg549_1, arg550_1, 1e-06)
    getitem_64 = native_layer_norm_17[0]
    convert_element_type_298 = torch.ops.prims.convert_element_type.default(arg1_1, torch.int32)
    cumsum_4 = torch.ops.aten.cumsum.default(convert_element_type_298, 0)
    constant_pad_nd_9 = torch.ops.aten.constant_pad_nd.default(cumsum_4, [1, 0], 0.0)
    mul_1112 = torch.ops.aten.mul.Tensor(constant_pad_nd_9, 4)
    cumsum_3 = torch.ops.aten.cumsum.default(sum_115, 0)
    constant_pad_nd_8 = torch.ops.aten.constant_pad_nd.default(cumsum_3, [1, 0], 0.0)
    add_819 = torch.ops.aten.add.Tensor(mul_1112, constant_pad_nd_8)
    view_306 = torch.ops.aten.reshape.default(addmm_176, [-1, 8, 32])
    native_layer_norm_41 = torch.ops.aten.native_layer_norm.default(view_306, [32], arg694_1, arg695_1, 1e-06)
    getitem_161 = native_layer_norm_41[0]
    view_307 = torch.ops.aten.reshape.default(addmm_177, [-1, 8, 32])
    native_layer_norm_42 = torch.ops.aten.native_layer_norm.default(view_307, [32], arg696_1, arg697_1, 1e-06)
    getitem_164 = native_layer_norm_42[0]
    convert_element_type_315 = torch.ops.prims.convert_element_type.default(add_819, torch.int32)
    convert_element_type_316 = torch.ops.prims.convert_element_type.default(add_819, torch.int32)
    view_308 = torch.ops.aten.reshape.default(addmm_178, [-1, 8, 32])
    return (
        getitem_61, getitem_64, mul_1112, constant_pad_nd_8, add_819, getitem_161, getitem_164,
        convert_element_type_315, convert_element_type_316, view_308,
    )

def make_inputs_zj_djw_multi4ln_64_1(device_str, seed=42):
    try:
        g = torch.Generator(device=device_str).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([1], torch.int64)  # contiguous
    _inp1 = _rand([64], torch.float16)  # contiguous
    _inp2 = _rand([64], torch.float16)  # contiguous
    _inp3 = _rand([64], torch.float16)  # contiguous
    _inp4 = _rand([64], torch.float16)  # contiguous
    _inp5 = _rand([32], torch.float16)  # contiguous
    _inp6 = _rand([32], torch.float16)  # contiguous
    _inp7 = _rand([32], torch.float16)  # contiguous
    _inp8 = _rand([32], torch.float16)  # contiguous
    _inp9 = _rand([124, 512], torch.float16)  # contiguous
    _inp10 = _rand([124, 512], torch.float16)  # contiguous
    _inp11 = _rand([1], torch.int64)  # contiguous
    _inp12 = _rand([400, 256], torch.float16)  # contiguous
    _inp13 = _rand([400, 256], torch.float16)  # contiguous
    _inp14 = _rand([400, 256], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13, _inp14,
    )





# ============================================================
# 测试用例覆盖矩阵
# ============================================================
# | 测试用例      | 脑图分支 | 场景                      | 参数化           |
# |--------------|---------|---------------------------|------------------|
# | TC_ENV_001   | 分支2   | NPU Welford 配置检查      | 1组              |
# | TC_RMS_001   | 分支2   | RMSNorm 前向              | 3dtype×3shape    |
# | TC_RMS_002   | 分支2   | RMSNorm 融合              | 3dtype×3mode     |
# | TC_RMS_003   | 分支2   | RMSNorm 反向              | 1组              |
# | TC_RMS_004   | 分支2   | RMSNorm 数值稳定性         | 3dtype×2分布     |
# | TC_BN_001    | 分支2   | BatchNorm 前向            | 3组dtype         |
# | TC_BN_002    | 分支2   | BatchNorm 融合            | 3dtype×3mode     |
# | TC_BN_003    | 分支2   | BatchNorm 反向            | 1组              |
# | TC_GN_001    | 分支2   | GroupNorm 前向            | 3dtype×3groups   |
# | TC_GN_002    | 分支2   | GroupNorm 融合            | 3dtype×3mode     |
# | TC_GN_003    | 分支2   | GroupNorm 反向            | 1组              |
# | TC_IN_001    | 分支2   | InstanceNorm 前向         | 3组dtype         |
# | TC_IN_002    | 分支2   | InstanceNorm 融合         | 3dtype×3mode     |
# | TC_IN_003    | 分支2   | InstanceNorm 反向         | 1组              |
# | TC_IN_004    | 分支2   | InstanceNorm 数值稳定性    | 3dtype×2分布     |
# | TC_SIMD_001  | 分支3   | 小规约精度 (<4096)         | 3组dtype         |
# | TC_SIMD_002  | 分支3   | 大规约精度 (>4096)         | 3组dtype         |
# | TC_FULL_001  | 分支4   | 全归约 (x轴=1)            | 3dtype×3shape    |
# | TC_TAIL_001  | 分支5   | 尾块大数吃小数 (fix5)      | 3dtype×4rnumel   |
# | TC_TAIL_002  | 分支5   | 极小/极大归约维度          | 3组dtype         |
# | TC_LN_INT_001| 分支6   | norm.py 集成 case 精度     | 65 case 参数化    |
# 注: LayerNorm 精度由 TC_LN_INT_001 (norm.py 集成 case) 覆盖.
# ============================================================


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s", "--tb=short", *sys.argv[1:]]))
