"""MobileViT-S 间接读取掩码的纯重排复现。

只保留一次特征图读取和一次写出。直接运行使用逻辑 NPU 0，设置 TRITON_INTERPRET=1 使用 CPU。
此处使用 8 × 144 子块，和整模中 K13 实际选中的 40 × 64 子块不同。
"""

import os

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
if INTERPRET:
    from torch._inductor.runtime import triton_helpers
    from triton.language.extra.cann import libdevice
else:
    import torch_npu
    from torch_npu._inductor.runtime.triton_helpers import libdevice
    from torch_npu._inductor.runtime.triton_helpers import npu_adapted_upstream_helpers as triton_helpers
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource


@triton.jit
def copy_patch(
    in_ptr0,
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
                                            (1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2
                                        ).to(tl.int32)
                                    )
                                )
                            )
                            + 2
                            * t1
                            * libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2).to(
                                tl.int32
                            )
                            + 4
                            * libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2).to(
                                tl.int32
                            )
                            * (
                                (
                                    (
                                        (y3 + ks0 * x4 + 144 * ks0 * v0)
                                        // (
                                            libdevice.ceil(
                                                (1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2
                                            ).to(tl.int32)
                                        )
                                    )
                                    % (
                                        144
                                        * ks2
                                        * libdevice.ceil(
                                            (1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2
                                        ).to(tl.int32)
                                    )
                                )
                            )
                        ),
                        t1_mask & v0_mask & x4_mask & y3_mask,
                    )
                    tl.store(
                        out_ptr0
                        + (
                            x4
                            + 36
                            * y3
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 8)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 8)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            + 36
                            * ks0
                            * z2
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 8)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 8)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            + 72
                            * ks0
                            * t1
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 8)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 8)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            + 144
                            * ks0
                            * v0
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 8)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                            * (
                                triton_helpers.div_floor_integer(
                                    1 + (triton_helpers.div_floor_integer((-1) + ks1, 8)),
                                    libdevice.ceil((1 + (triton_helpers.div_floor_integer((-1) + ks1, 8))) / 2).to(
                                        tl.int32
                                    ),
                                )
                            )
                        ),
                        tmp0,
                        t1_mask & v0_mask & x4_mask & y3_mask,
                    )


def run(x, out, t):
    grid = (1, 1, 32)
    args = (x, out, 256, 256, 1, 1, 2, 2, 256, 144, 1, 2, 8)
    tile = (1, t, 8, 144)
    if INTERPRET:
        import numpy as np
        from triton.runtime.interpreter import TensorHandle

        sizes = [tl.tensor(TensorHandle(np.array([s], dtype=np.int64), tl.int64), tl.int64) for s in args[2:5]]
        copy_patch[grid](x, out, *sizes, *args[5:], *tile)
        return
    sig = dict(zip(copy_patch.arg_names, ["*fp32"] * 2 + ["i64"] * 3 + ["i32"] * 8))
    const = dict(zip(copy_patch.arg_names[-4:], tile))
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(2)}
    target = GPUTarget("npu", torch.npu.get_device_properties(0).name, 32)
    opts = dict(
        num_warps=1,
        num_stages=2,
        debug=False,
        compile_mode="simd_simt_template",
        multibuffer=False,
        block_batching_factor=1,
    )
    binary = triton.compile(ASTSource(copy_patch, sig, const, attrs), target=target, options=opts)
    if hasattr(binary.packed_metadata, "_asdict"):
        binary.packed_metadata = binary.packed_metadata._asdict()
    binary[grid](*args)


def main():
    if not INTERPRET:
        torch.npu.set_device(0)
    x = torch.arange(1, 144 * 32 * 32 + 1, dtype=torch.float32).reshape(1, 144, 32, 32)
    ref = x.reshape(1, 144, 16, 2, 16, 2).permute(0, 3, 5, 2, 4, 1).reshape(4, 256, 144)
    device = "cpu" if INTERPRET else "npu:0"
    print("device", device, "input", x.shape, x.stride(), "output", ref.shape, "dtype", x.dtype)
    inputs = x.to(device)
    for t in (2, 1):
        out = torch.full_like(ref, -10.0, device=device)
        run(inputs, out, t)
        got = out.cpu()
        bad = got != ref
        print(
            f"T1BLOCK_SUB={t} bad={bad.sum().item()}/{ref.numel()} "
            f"zero={(got == 0).sum().item()} unwritten={(got == -10).sum().item()}"
        )
        if bad.any():
            pos = tuple(bad.nonzero()[0].tolist())
            print("first", pos, "got", got[pos].item(), "expected", ref[pos].item())
            pattern = (torch.arange(8 * 144).reshape(8, 144) % 256 >= 128).repeat(256 // 8, 1)
            print("matches mask pattern", torch.equal(got, ref.masked_fill(pattern, 0)))
        if INTERPRET or t == 1:
            torch.testing.assert_close(got, ref, atol=0, rtol=0)


if __name__ == "__main__":
    main()
