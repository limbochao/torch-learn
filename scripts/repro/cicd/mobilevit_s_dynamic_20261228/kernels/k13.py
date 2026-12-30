"""MobileViT-S K13. Run directly on NPU or set TRITON_INTERPRET=1 for CPU.

The default uses the model's 40 x 64 tile with multibuffering.
Use --case mask for the separate 8 x 144 mask failure with multibuffering disabled.
"""

import argparse
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

INTERPRET = os.getenv("TRITON_INTERPRET") == "1"
if INTERPRET:
    from torch._inductor.runtime import triton_helpers
    from triton.language.extra.cann import libdevice
else:
    import torch_npu
    from torch_npu._inductor.runtime.triton_helpers import libdevice, npu_adapted_upstream_helpers as triton_helpers
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource


@triton.jit
def triton_poi_fused__unsafe_view_clone_native_lay_13(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ks0, ks1, ks2, v0_numel, t1_numel, z2_numel, y3_numel, x4_numel, V0BLOCK, T1BLOCK, Y3BLOCK, V0BLOCK_SUB: tl.constexpr, T1BLOCK_SUB: tl.constexpr, Y3BLOCK_SUB: tl.constexpr, X4BLOCK_SUB: tl.constexpr):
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
                    tmp0 = tl.load(in_ptr0 + (z2 + 2 * (y3 % libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32)) + 2 * t1 * libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32) + 4 * libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32) * (((y3 + ks0 * x4 + 144 * ks0 * v0) // libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32)) % (144 * ks2 * libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32)))), t1_mask & v0_mask & x4_mask & y3_mask)
                    tmp1 = tl.load(in_ptr1 + (y3 + ks0 * z2 + 2 * ks0 * t1 + 4 * ks0 * v0), t1_mask & v0_mask & y3_mask)
                    tmp3 = tl.load(in_ptr2 + (y3 + ks0 * z2 + 2 * ks0 * t1 + 4 * ks0 * v0), t1_mask & v0_mask & y3_mask)
                    tmp11 = tl.load(in_ptr3 + x4, x4_mask)
                    tmp13 = tl.load(in_ptr4 + x4, x4_mask)
                    tmp2 = tmp0 - tmp1
                    tmp4 = (36 * triton_helpers.div_floor_integer(1 + triton_helpers.div_floor_integer(-1 + ks1, 8), libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int64)) * triton_helpers.div_floor_integer(1 + triton_helpers.div_floor_integer(-1 + ks1, 8), libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int64))).to(tl.float32)
                    tmp5 = tmp4.to(tl.float32)
                    tmp6 = tmp3 / tmp5
                    tmp7 = tl.full([1, 1, 1, 1, 1], 1e-05, tl.float32)
                    tmp8 = tmp6 + tmp7
                    tmp9 = libdevice.rsqrt(tmp8)
                    tmp10 = tmp2 * tmp9
                    tmp12 = tmp10 * tmp11
                    tmp14 = tmp12 + tmp13
                    tl.store(out_ptr0 + (x4 + 36 * y3 * triton_helpers.div_floor_integer(1 + triton_helpers.div_floor_integer(-1 + ks1, 8), libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32)) * triton_helpers.div_floor_integer(1 + triton_helpers.div_floor_integer(-1 + ks1, 8), libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32)) + 36 * ks0 * z2 * triton_helpers.div_floor_integer(1 + triton_helpers.div_floor_integer(-1 + ks1, 8), libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32)) * triton_helpers.div_floor_integer(1 + triton_helpers.div_floor_integer(-1 + ks1, 8), libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32)) + 72 * ks0 * t1 * triton_helpers.div_floor_integer(1 + triton_helpers.div_floor_integer(-1 + ks1, 8), libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32)) * triton_helpers.div_floor_integer(1 + triton_helpers.div_floor_integer(-1 + ks1, 8), libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32)) + 144 * ks0 * v0 * triton_helpers.div_floor_integer(1 + triton_helpers.div_floor_integer(-1 + ks1, 8), libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32)) * triton_helpers.div_floor_integer(1 + triton_helpers.div_floor_integer(-1 + ks1, 8), libdevice.ceil((1 + triton_helpers.div_floor_integer(-1 + ks1, 8)) / 2).to(tl.int32))), tmp14, t1_mask & v0_mask & x4_mask & y3_mask)

kernel = triton_poi_fused__unsafe_view_clone_native_lay_13
INDEX = 13
CHANNELS = 144
SPATIAL = 256
RESIDUALS = 0
NORMALIZE = True
OUT = 5
CONFIG = ((1, 2, 40), (1, 2, 40, 64), True)
MASK_CONFIG = ((1, 2, 40), (1, 2, 8, 144), False)
ALIGNED = (0, 1, 2, 3, 4, 5)
SIGNATURE = {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ks0': 'i64', 'ks1': 'i64', 'ks2': 'i64', 'v0_numel': 'i32', 't1_numel': 'i32', 'z2_numel': 'i32', 'y3_numel': 'i32', 'x4_numel': 'i32', 'V0BLOCK': 'i32', 'T1BLOCK': 'i32', 'Y3BLOCK': 'i32'}

SIZES = (SPATIAL, 256, 8, 8, 2, 2, SPATIAL, CHANNELS)


def patches(x):
    b, c, h, w = x.shape
    return x.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 3, 5, 2, 4, 1).reshape(b * 4, SPATIAL, c)


def make_inputs():
    torch.manual_seed(1337)
    side = int(SPATIAL**0.5) * 2
    host = [torch.randn(8, CHANNELS, side, side)]
    p = patches(host[0])
    for _ in range(RESIDUALS):
        bias, flat = torch.randn(CHANNELS), torch.randn(32 * SPATIAL, CHANNELS)
        host.extend([bias, flat])
        p = p + (bias + flat.reshape_as(p))
    if NORMALIZE:
        mean = p.mean(-1, keepdim=True)
        ss = (p - mean).square().sum(-1, keepdim=True)
        strides = (SPATIAL, 1, 32 * SPATIAL)
        host.extend([mean.as_strided(mean.shape, strides), ss.as_strided(ss.shape, strides)])
        host.extend([torch.randn(CHANNELS), torch.randn(CHANNELS)])
    return host


def eager(host):
    p = patches(host[0])
    for i in range(1, 1 + 2 * RESIDUALS, 2):
        p = p + (host[i] + host[i + 1].reshape_as(p))
    if NORMALIZE:
        mean, ss, w, b = host[-4:]
        p = (p - mean) * torch.rsqrt(ss / CHANNELS + 1e-5) * w + b
    return p


def compute(host, blocks, tile, mb):
    grid = tuple((n + b - 1) // b for n, b in zip((8, 2, SPATIAL), blocks, strict=True))
    out = torch.full((32, SPATIAL, CHANNELS), float("nan"))
    args = (*SIZES, *blocks)
    if INTERPRET:
        import numpy as np
        from triton.runtime.interpreter import InterpretedFunction, TensorHandle

        if not isinstance(kernel, InterpretedFunction):
            raise RuntimeError("TRITON_INTERPRET=1 must be set before importing Triton")

        # Small Python integers would otherwise be inferred as i32 for the three i64 symbols.
        sizes = [tl.tensor(TensorHandle(np.array([s], dtype=np.int64), tl.int64), tl.int64) for s in args[:3]]
        kernel[grid](*host, out, *sizes, *args[3:], *tile)
        return out

    const = dict(zip(kernel.arg_names[-4:], tile, strict=True))
    target = GPUTarget("npu", torch.npu.get_device_properties(0).name, 32)
    opts = dict(
        num_warps=1,
        num_stages=2,
        debug=False,
        compile_mode="simd_simt_template",
        multibuffer=mb,
        block_batching_factor=1,
    )
    attrs = {(i,): [["tt.divisibility", 16]] for i in ALIGNED}
    binary = triton.compile(ASTSource(kernel, SIGNATURE, const, attrs), target=target, options=opts)
    if hasattr(binary.packed_metadata, "_asdict"):
        binary.packed_metadata = binary.packed_metadata._asdict()
    inputs = [x.npu() for x in host]
    out = out.npu()
    binary[grid](*inputs, out, *args)
    return out.cpu()


def check(snapshot=None, configs=None, repeat=1):
    if snapshot:
        before, _ = torch.load(snapshot, weights_only=True, map_location="cpu")
        assert tuple(before[OUT + 1 :]) == SIZES
        host = before[:OUT]
    else:
        host = make_inputs()
    ref = eager(host)

    if configs is None:
        configs = [("repro", CONFIG)]
    for label, (blocks, tile, mb) in configs:
        for run in range(repeat):
            got = compute(host, blocks, tile, mb)
            bad = int((~torch.isclose(got, ref, atol=1e-3, rtol=1e-3)).sum())
            peak = float((got - ref).abs().max())
            row = dict(
                k=INDEX,
                case=label,
                mode="interpreter" if INTERPRET else "npu",
                run=run,
                blocks=blocks,
                tile=tile,
                npu_multibuffer=mb,
                bad=bad,
                total=ref.numel(),
                max_abs=peak,
                input=Path(snapshot).name if snapshot else "random",
            )
            print(json.dumps(row), flush=True)
            if INTERPRET:
                torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("model", "mask"), default="model")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not INTERPRET:
        torch.npu.set_device(0)
    config = CONFIG if args.case == "model" else MASK_CONFIG
    check(args.snapshot, configs=[(args.case, config)], repeat=args.repeat)
