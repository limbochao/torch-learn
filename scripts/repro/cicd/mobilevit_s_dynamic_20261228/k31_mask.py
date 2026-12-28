"""MobileViT-S 动态 shape 推理。对比 K31 在 T1BLOCK_SUB 取 2 和 1 时的间接读取。

直接运行会在逻辑 NPU 0 上测试失败配置及对照配置。设置 TRITON_INTERPRET=1 可在 CPU 检查原始分块的计算。
默认使用固定随机输入。可选的 --snapshot 接收单次调用的 (before, after) 参数列表，输出位于索引 5。
"""

import argparse
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
if INTERPRET:
    from torch._inductor.runtime import triton_helpers
else:
    import torch_npu
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from torch_npu._inductor.runtime.triton_helpers import npu_adapted_upstream_helpers as triton_helpers


# 保留原 kernel 的动态索引和广播表达式，以免等价化简改变设备编译结果。
@triton.jit
def triton_poi_fused__unsafe_view_clone_native_lay_31(
    in_ptr0,
    in_ptr1,
    in_ptr2,
    in_ptr3,
    in_ptr4,
    out_ptr0,
    ks0,
    ks1,
    ks2,
    v0_numel,
    t1_numel,
    z2_numel,
    y3_numel,
    x4_numel,
    V0BLOCK,
    T1BLOCK,
    Y3BLOCK,
    V0BLOCK_SUB: tl.constexpr,
    T1BLOCK_SUB: tl.constexpr,
    Y3BLOCK_SUB: tl.constexpr,
    X4BLOCK_SUB: tl.constexpr,
):
    vnumel = v0_numel
    t1_numel = 2
    tnumel = t1_numel
    z2_numel = 2
    znumel = z2_numel
    Z2BLOCK_SUB: tl.constexpr = 2
    ynumel = y3_numel
    xnumel = x4_numel
    v0_offset = tl.program_id(0) * V0BLOCK
    base_v0 = tl.arange(0, V0BLOCK_SUB)
    loops_v0 = (V0BLOCK + V0BLOCK_SUB - 1) // V0BLOCK_SUB
    t1_offset = tl.program_id(1) * T1BLOCK
    base_t1 = tl.arange(0, T1BLOCK_SUB)
    loops_t1 = (T1BLOCK + T1BLOCK_SUB - 1) // T1BLOCK_SUB
    base_z2 = tl.arange(0, Z2BLOCK_SUB)
    y3_offset = tl.program_id(2) * Y3BLOCK
    base_y3 = tl.arange(0, Y3BLOCK_SUB)
    loops_y3 = (Y3BLOCK + Y3BLOCK_SUB - 1) // Y3BLOCK_SUB
    base_x4 = tl.arange(0, X4BLOCK_SUB)
    loops_x4 = (x4_numel + X4BLOCK_SUB - 1) // X4BLOCK_SUB
    for loop_v0 in range(loops_v0):
        voffset = v0_offset + loop_v0 * V0BLOCK_SUB
        v0_index_1d = voffset + base_v0
        v0 = v0_index_1d[:, None, None, None, None]
        vindex = v0
        v0_mask_1d = v0_index_1d < min(V0BLOCK + v0_offset, v0_numel)
        v0_mask = v0_mask_1d[:, None, None, None, None]
        for loop_t1 in range(loops_t1):
            toffset = t1_offset + loop_t1 * T1BLOCK_SUB
            t1_index_1d = toffset + base_t1
            t1 = t1_index_1d[None, :, None, None, None]
            tindex = t1
            t1_mask_1d = t1_index_1d < min(T1BLOCK + t1_offset, t1_numel)
            t1_mask = t1_mask_1d[None, :, None, None, None]
            for loop_y3 in range(loops_y3):
                yoffset = y3_offset + loop_y3 * Y3BLOCK_SUB
                y3_index_1d = yoffset + base_y3
                y3 = y3_index_1d[None, None, None, :, None]
                yindex = y3
                y3_mask_1d = y3_index_1d < min(Y3BLOCK + y3_offset, y3_numel)
                y3_mask = y3_mask_1d[None, None, None, :, None]
                for loop_x4 in range(loops_x4):
                    xoffset = loop_x4 * X4BLOCK_SUB
                    x4_index_1d = xoffset + base_x4
                    x4 = x4_index_1d[None, None, None, None, :]
                    xindex = x4
                    x4_mask_1d = x4_index_1d < x4_numel
                    x4_mask = x4_mask_1d[None, None, None, None, :]
                    zoffset = 0
                    z2_index_1d = zoffset + base_z2
                    z2 = z2_index_1d[None, None, :, None, None]
                    zindex = z2
                    tmp0 = tl.load(
                        in_ptr0
                        + (
                            z2
                            + 2
                            * (
                                (
                                    y3
                                    % (
                                        libdevice.ceil(
                                            (1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2
                                        ).to(tl.int32)
                                    )
                                )
                            )
                            + 2
                            * t1
                            * libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2).to(
                                tl.int32
                            )
                            + 4
                            * libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2).to(
                                tl.int32
                            )
                            * (
                                (
                                    (
                                        (y3 + ks0 * x4 + 192 * ks0 * v0)
                                        // (
                                            libdevice.ceil(
                                                (1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2
                                            ).to(tl.int32)
                                        )
                                    )
                                    % (
                                        192
                                        * ks2
                                        * libdevice.ceil(
                                            (1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2
                                        ).to(tl.int32)
                                    )
                                )
                            )
                        ),
                        t1_mask & v0_mask & x4_mask & y3_mask,
                    )
                    tmp1 = tl.load(
                        in_ptr1 + (y3 + ks0 * z2 + 2 * ks0 * t1 + 4 * ks0 * v0), t1_mask & v0_mask & y3_mask
                    )
                    tmp3 = tl.load(
                        in_ptr2 + (y3 + ks0 * z2 + 2 * ks0 * t1 + 4 * ks0 * v0), t1_mask & v0_mask & y3_mask
                    )
                    tmp11 = tl.load(in_ptr3 + (x4), x4_mask)
                    tmp13 = tl.load(in_ptr4 + (x4), x4_mask)
                    tmp2 = tmp0 - tmp1
                    tmp4 = (
                        48
                        * (
                            triton_helpers.div_floor_integer(
                                1 + (triton_helpers.div_floor_integer((-1) + ks1, 16)),
                                libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2).to(
                                    tl.int64
                                ),
                            )
                        )
                        * (
                            triton_helpers.div_floor_integer(
                                1 + (triton_helpers.div_floor_integer((-1) + ks1, 16)),
                                libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2).to(
                                    tl.int64
                                ),
                            )
                        )
                    ).to(tl.float32)
                    tmp5 = (tmp4).to(tl.float32)
                    tmp6 = tmp3 / tmp5
                    tmp7 = tl.full([1, 1, 1, 1, 1], 1e-05, tl.float32)
                    tmp8 = tmp6 + tmp7
                    tmp9 = libdevice.rsqrt(tmp8)
                    tmp10 = tmp2 * tmp9
                    tmp12 = tmp10 * tmp11
                    tmp14 = tmp12 + tmp13
                    tl.store(
                        out_ptr0
                        + (
                            x4
                            + 48
                            * y3
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 16)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 16)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            + 48
                            * ks0
                            * z2
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 16)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 16)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            + 96
                            * ks0
                            * t1
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 16)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 16)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            + 192
                            * ks0
                            * v0
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 16)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 16)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 16))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                        ),
                        tmp14,
                        t1_mask & v0_mask & x4_mask & y3_mask,
                    )


kernel = triton_poi_fused__unsafe_view_clone_native_lay_31


def make_inputs():
    torch.manual_seed(1337)
    x = torch.randn(8, 192, 16, 16)
    p = unpack(x)
    mean = p.mean(-1, keepdim=True)
    ss = (p - mean).square().sum(-1, keepdim=True)
    strides = (SPATIAL, 1, 32 * SPATIAL)
    mean = mean.as_strided(mean.shape, strides)
    ss = ss.as_strided(ss.shape, strides)
    return [x, mean, ss, torch.randn(192), torch.randn(192)]


def unpack(x):
    return x.reshape(8, 192, 8, 2, 8, 2).permute(0, 3, 5, 2, 4, 1).reshape(32, 64, 192)


def eager(x, mean, ss, scale, bias):
    return (unpack(x) - mean) * torch.rsqrt(ss / 192 + 1e-5) * scale + bias


INDEX = 31
CHANNELS = 192
SPATIAL = 64
BLOCKS = (2, 2, 5)
GRID = (4, 1, 13)
CONFIGS = [(2, False), (1, False)]


def compute(host, t_sub, multibuffer):
    out = torch.full((32, SPATIAL, CHANNELS), float("nan"))
    args = (SPATIAL, 256, 8, 8, 2, 2, SPATIAL, CHANNELS, *BLOCKS)
    tile = (1, t_sub, BLOCKS[2], 64)
    if INTERPRET:
        # 防止解释器将较小的 ks0、ks1、ks2 推断为 i32。
        import numpy as np
        from triton.runtime.interpreter import TensorHandle

        sizes = [tl.tensor(TensorHandle(np.array([s], dtype=np.int64), tl.int64), tl.int64) for s in args[:3]]
        kernel[GRID](*host, out, *sizes, *args[3:], *tile)
        return out
    sig = dict(zip(kernel.arg_names, ["*fp32"] * 6 + ["i64"] * 3 + ["i32"] * 8))
    const = dict(zip(kernel.arg_names[-4:], tile))
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(6)}
    target = GPUTarget("npu", torch.npu.get_device_properties(0).name, 32)
    opts = dict(
        num_warps=1,
        num_stages=2,
        debug=False,
        compile_mode="simd_simt_template",
        multibuffer=multibuffer,
        block_batching_factor=1,
    )
    binary = triton.compile(ASTSource(kernel, sig, const, attrs), target=target, options=opts)
    if hasattr(binary.packed_metadata, "_asdict"):
        binary.packed_metadata = binary.packed_metadata._asdict()
    inputs = [x.npu() for x in host]
    out = out.npu()
    binary[GRID](*inputs, out, *args)
    return out.cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path)
    options = parser.parse_args()
    torch.set_num_threads(4)
    if not INTERPRET:
        torch.npu.set_device(0)
    captured = None
    if options.snapshot:
        before, after = torch.load(options.snapshot, weights_only=True, map_location="cpu")
        host, captured = before[:5], after[5]
        assert tuple(before[6:]) == (SPATIAL, 256, 8, 8, 2, 2, SPATIAL, CHANNELS)
    else:
        host = make_inputs()
    ref = eager(*host)
    print("kernel", INDEX, "interpreter", INTERPRET, "grid", GRID, "blocks", BLOCKS)
    print("input", [(tuple(x.shape), x.stride(), str(x.dtype)) for x in host])
    configs = CONFIGS[:1] if INTERPRET else CONFIGS
    for t_sub, mb in configs:
        got = compute(host, t_sub, mb)
        wrong = ~torch.isclose(got, ref, rtol=1e-3, atol=1e-3)
        print(
            f"T1BLOCK_SUB={t_sub} multibuffer={mb} bad={wrong.sum().item()}/{ref.numel()} "
            f"max_abs={(got - ref).abs().max().item():.8g}"
        )
        if wrong.any():
            first = tuple(wrong.nonzero()[0].tolist())
            print("first", first, "got", got[first].item(), "expected", ref[first].item())
            # 5 × 64 平面中，局部下标为 128 到 255 的元素对应第 2、3 行。
            rows = torch.arange(SPATIAL) % BLOCKS[2]
            dropped = (rows == 2) | (rows == 3)
            x, mean, ss, scale, bias = host
            p = unpack(x).masked_fill(dropped[None, :, None], 0)
            predicted = (p - mean) * torch.rsqrt(ss / CHANNELS + 1e-5) * scale + bias
            print("max_abs vs masked read", (got - predicted).abs().max().item())
        if captured is not None:
            print("max_abs vs captured output", (got - captured).abs().max().item())
        if INTERPRET or (t_sub, mb) != CONFIGS[0]:
            torch.testing.assert_close(got, ref, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    main()
