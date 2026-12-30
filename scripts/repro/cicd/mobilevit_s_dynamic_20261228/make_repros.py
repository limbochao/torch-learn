"""生成 9 个独立的 MobileViT-S Triton 复现脚本，每个脚本仅依赖 PyTorch 和 Triton Ascend 环境。

python make_repros.py --output-dir /tmp/mobilevit_repros
python /tmp/mobilevit_repros/k35.py
TRITON_INTERPRET=1 python /tmp/mobilevit_repros/k35.py

默认选用 12 月 28 日的分块，加 --date 20261230 使用更新后整模实测的分块。
块内 z 维固定为 2，tile 依次记录 V0、T1、Y3、X4。设备运行使用逻辑卡 0。
"""

import argparse
from pathlib import Path
from textwrap import indent

# K 编号、通道数、下采样倍数、残差项数、启动块、子块、multibuffer。
CASES = [
    (13, 144, 8, 0, (1, 2, 40), (1, 2, 40, 64), True),
    (17, 144, 8, 1, (1, 2, 40), (1, 2, 40, 64), True),
    (19, 144, 8, 2, (1, 2, 40), (1, 1, 40, 64), False),
    (31, 192, 16, 0, (2, 2, 5), (1, 2, 5, 64), False),
    (35, 192, 16, 1, (2, 2, 5), (1, 2, 5, 192), True),
    (37, 192, 16, 2, (2, 2, 5), (1, 2, 5, 192), False),
    (50, 240, 32, 0, (1, 2, 3), (1, 2, 3, 128), True),
    (54, 240, 32, 1, (1, 2, 3), (1, 2, 3, 240), False),
    (56, 240, 32, 2, (1, 2, 3), (1, 2, 3, 240), False),
]

# 12 月 30 日重新调优后发生变化的分块和多缓冲选项。
CHANGED_1230 = {
    19: ((2, 1, 40), (1, 1, 40, 64), False),
    31: ((2, 2, 5), (1, 2, 5, 192), True),
    35: ((2, 2, 5), (1, 2, 5, 192), False),
    37: ((2, 2, 5), (2, 2, 5, 64), False),
    50: ((1, 2, 3), (1, 1, 3, 240), True),
    54: ((1, 2, 3), (1, 2, 3, 128), False),
    56: ((1, 2, 3), (1, 2, 3, 64), False),
}

HEADER = """import argparse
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


"""

LOOPS = """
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
"""

# 三段计算分别对应 patch 归一化、一次残差后归一化、两次残差。
BODIES = (
    """tmp1 = tl.load(in_ptr1 + ({stats}), {rows})
tmp3 = tl.load(in_ptr2 + ({stats}), {rows})
tmp11 = tl.load(in_ptr3 + x4, x4_mask)
tmp13 = tl.load(in_ptr4 + x4, x4_mask)
tmp2 = tmp0 - tmp1
tmp4 = ({size}).to(tl.float32)
tmp5 = tmp4.to(tl.float32)
tmp6 = tmp3 / tmp5
tmp7 = tl.full([1, 1, 1, 1, 1], 1e-05, tl.float32)
tmp8 = tmp6 + tmp7
tmp9 = libdevice.rsqrt(tmp8)
tmp10 = tmp2 * tmp9
tmp12 = tmp10 * tmp11
tmp14 = tmp12 + tmp13
""",
    """tmp1 = tl.load(in_ptr1 + x4, x4_mask)
tmp2 = tl.load(in_ptr2 + ({residual}), {mask})
tmp5 = tl.load(in_ptr3 + ({stats}), {rows})
tmp7 = tl.load(in_ptr4 + ({stats}), {rows})
tmp15 = tl.load(in_ptr5 + x4, x4_mask)
tmp17 = tl.load(in_ptr6 + x4, x4_mask)
tmp3 = tmp1 + tmp2
tmp4 = tmp0 + tmp3
tmp6 = tmp4 - tmp5
tmp8 = ({size}).to(tl.float32)
tmp9 = tmp8.to(tl.float32)
tmp10 = tmp7 / tmp9
tmp11 = tl.full([1, 1, 1, 1, 1], 1e-05, tl.float32)
tmp12 = tmp10 + tmp11
tmp13 = libdevice.rsqrt(tmp12)
tmp14 = tmp6 * tmp13
tmp16 = tmp14 * tmp15
tmp18 = tmp16 + tmp17
""",
    """tmp1 = tl.load(in_ptr1 + x4, x4_mask)
tmp2 = tl.load(in_ptr2 + ({residual}), {mask})
tmp5 = tl.load(in_ptr3 + x4, x4_mask)
tmp6 = tl.load(in_ptr4 + ({residual}), {mask})
tmp3 = tmp1 + tmp2
tmp4 = tmp0 + tmp3
tmp7 = tmp5 + tmp6
tmp8 = tmp4 + tmp7
""",
)

DRIVER = """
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
        from triton.runtime.interpreter import TensorHandle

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


def cases():
    yield "selected", SELECTED
    blocks, (v, t, y, x), mb = SELECTED
    if mb:
        yield "mb_off", (blocks, (v, t, y, x), False)
    if t != 1:
        yield "t1", (blocks, (v, 1, y, x), mb)
    if CHANNELS == 144:
        yield "mask", ((1, 2, 40), (1, 2, 8, 144), False)


def check(snapshot=None, configs=None, repeat=1):
    if snapshot:
        before, after = torch.load(snapshot, weights_only=True, map_location="cpu")
        assert tuple(before[OUT + 1 :]) == SIZES
        host = before[:OUT]
    else:
        host = make_inputs()
    ref = eager(host)

    def errors(x):
        bad = ~torch.isclose(x, ref, atol=1e-3, rtol=1e-3)
        return int(bad.sum()), float((x - ref).abs().max())

    for label, (blocks, tile, mb) in configs if configs is not None else cases():
        for run in range(repeat):
            got = compute(host, blocks, tile, mb)
            bad, peak = errors(got)
            row = dict(
                k=INDEX,
                case=label,
                mode="cpu" if INTERPRET else "npu",
                run=run,
                blocks=blocks,
                tile=tile,
                mb=mb,
                bad=bad,
                total=ref.numel(),
                max_abs=peak,
                input=Path(snapshot).name if snapshot else "random",
            )
            if snapshot:
                row["captured_bad"] = errors(after[OUT])[0]
                row["diff_captured"] = float((got - after[OUT]).abs().max())
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not INTERPRET:
        torch.npu.set_device(0)
    check(args.snapshot, repeat=args.repeat)
"""


def computation(channels, stride, residuals):
    # 保留动态索引、整除顺序和 i32 / i64 转换。重复的子表达式在生成脚本时展开。
    side = f"1 + triton_helpers.div_floor_integer(-1 + ks1, {stride})"
    half = f"libdevice.ceil(({side}) / 2)"
    width = f"{half}.to(tl.int32)"
    ratio = f"triton_helpers.div_floor_integer({side}, {width})"
    ratio64 = f"triton_helpers.div_floor_integer({side}, {half}.to(tl.int64))"
    c = channels
    mask = "t1_mask & v0_mask & x4_mask & y3_mask"
    patch = (
        f"z2 + 2 * (y3 % {width}) + 2 * t1 * {width} + 4 * {width} * "
        f"(((y3 + ks0 * x4 + {c} * ks0 * v0) // {width}) % ({c} * ks2 * {width}))"
    )
    body = BODIES[residuals].format(
        stats="y3 + ks0 * z2 + 2 * ks0 * t1 + 4 * ks0 * v0",
        rows="t1_mask & v0_mask & y3_mask",
        mask=mask,
        residual=f"x4 + {c} * y3 + {c} * ks0 * z2 + {c * 2} * ks0 * t1 + {c * 4} * ks0 * v0",
        size=f"{c // 4} * {ratio64} * {ratio64}",
    )
    terms = (f"{c // 4} * y3", f"{c // 4} * ks0 * z2", f"{c // 2} * ks0 * t1", f"{c} * ks0 * v0")
    output = "x4 + " + " + ".join(f"{term} * {ratio} * {ratio}" for term in terms)
    value = ("tmp14", "tmp18", "tmp8")[residuals]
    load = f"tmp0 = tl.load(in_ptr0 + ({patch}), {mask})"
    store = f"tl.store(out_ptr0 + ({output}), {value}, {mask})"
    return indent(f"{load}\n{body}{store}\n", " " * 20)


def render(index, channels, stride, residuals, blocks, tile, mb, *, date):
    if date == "20261230" and index in CHANGED_1230:
        blocks, tile, mb = CHANGED_1230[index]
    suffix = "add_addmm_clone_" if residuals else "clone_native_lay"
    name = f"triton_poi_fused__unsafe_view_{suffix}_{index}"
    out = 7 if residuals == 1 else 5
    args = [f"in_ptr{i}" for i in range(out)] + ["out_ptr0", "ks0", "ks1", "ks2"]
    args.extend(["v0_numel", "t1_numel", "z2_numel", "y3_numel", "x4_numel", "V0BLOCK", "T1BLOCK", "Y3BLOCK"])
    sig = dict(zip(args, ["*fp32"] * (out + 1) + ["i64"] * 3 + ["i32"] * 8, strict=True))
    args.extend(f"{key}BLOCK_SUB: tl.constexpr" for key in ("V0", "T1", "Y3", "X4"))
    signature = f"@triton.jit\ndef {name}({', '.join(args)}):"
    # 192 通道的三个 kernel 额外标注了 x4_numel 的对齐。
    aligned = tuple(range(out + 1)) + ((out + 8,) if channels == 192 else ())
    metadata = f"""
kernel = {name}
INDEX = {index}
CHANNELS = {channels}
SPATIAL = {(256 // stride // 2) ** 2}
RESIDUALS = {residuals}
NORMALIZE = {residuals < 2}
OUT = {out}
SELECTED = {(blocks, tile, mb)}
ALIGNED = {aligned}
SIGNATURE = {sig}
"""
    title = f'"""MobileViT-S K{index}. Run directly on NPU or set TRITON_INTERPRET=1 for CPU."""\n\n'
    return title + HEADER + signature + LOOPS + computation(channels, stride, residuals) + metadata + DRIVER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--date", choices=("20261228", "20261230"), default="20261228")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {args.output_dir / f"k{case[0]}.py": case for case in CASES}
    for path in outputs:
        if path.exists():
            parser.error(f"{path} 已存在，请选择新的输出目录")
    for path, case in outputs.items():
        with path.open("x", encoding="utf-8") as handle:
            handle.write(render(*case, date=args.date))
        print(path)


if __name__ == "__main__":
    main()
