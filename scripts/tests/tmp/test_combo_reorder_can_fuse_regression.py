#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""问题5/DTS2026112828452 回归用例: is_reorder_round 非法融合导致 combo kernel 报错.

问题单(问题5.txt):
    DTS2026112828452
    问题现象: is_reorder_round 影响融合行为, 导致现场 combo kernel 报错
    修改 PR: https://gitcode.com/Ascend/pytorch/pull/50500

根因链(详见同目录 DTS2026112828452分析结论.md):
    1) PR 50311(Combo 独立分块重构)重写 fuse_nodes_once() 时, 丢掉了循环内的
       can_fuse(node1, node2) 二次合法性检查 —— 融合调度的"裁决闸"缺失;
    2) 融合候选生成是"提议(宽松)/裁决(严格)"分层: 第 0 轮按组件分组(有结构
       约束, 归约与 cat 不会配对), reorder 轮按重排后的邻接(只看谁挨着谁,
       无结构约束);
    3) 三路归约输出经 torch.cat 拼接的图, reorder 轮把"归约节点(行坐标系,
       DSL 展平为 x3) + cat 写入节点(元素坐标系 x4/x5)"提议进同一个
       SequentialComboKernelGrid, 裁决闸已不存在 -> 非法融合得逞;
    4) codegen 无守卫, 静默产出两套轴体系并存的病态 kernel: launcher 签名
       需要 X5BLOCK, autotune 候选只按归约成员轴空间生成(只有 X3BLOCK)
       -> 运行期 autotune 预跑直接
       TypeError: launcher() missing 1 required positional argument: 'X5BLOCK'

修复(PR 50500):
    动作1(本 DTS 主体): scheduler.py 融合循环内恢复
        if self.can_fuse(node1, node2) and not self.will_fusion_create_cycle(...)
    恢复后归约与 cat 保持各自调度边界: 三路归约拆成两个 ComboKernel(运行时
    参数 X1BLOCK, 402 个候选全部提供, 自洽), cat 由独立 pointwise
    ComboKernel 完成.
    动作2(同 PR 捎带): prims.rev.default 加回 NPU_EXTRA_FALLBACK_LIST, 堵住
    负步长破坏 NPU 正向搬运快速路径造成的 33.86 倍性能劣化(本文件用例 4/5).

触发条件(缺陷构建, 经问题版本实跑校准修订):
    1) config.patch(combo_kernels=True, max_autotune=True) 必须显式开启:
       不开 max_autotune 则无调优候选回放, DTS 的
       "launcher() missing 'X5BLOCK'" 形态不会出现(此前版本用例漏配,
       问题版本上全 PASS 的直接原因);
    2) 图结构必须为官方 PR 50500 复现测试形态: 两路 mean(dim=[2]) 中间维
       归约([199,10,6,64] -> [199,10,64]) + reshape [199,640] + 五段 cat
       (官方注释: 五段才走 ConcatKernel 并保留 strided cat 写入,
       三段以下走普通 pointwise 不触发);
    3) 规模必须到官方量级(B=199, cat 行宽 3200): reorder 轮候选配对与
       combo 分区对规模敏感, 31x64 小图即使缺陷构建也不触发;
    4) 融合调度走 reorder 轮(默认 max_fusion_rounds=2 即含 reorder 轮).

判读:
    - 缺陷构建(无 can_fuse 二次检查): 用例 1 在 autotune 预跑阶段直接
      TypeError: launcher() missing 'X5BLOCK' -> FAIL(确定性, 不依赖数据);
      用例 2 检查子核分块轴、网格和启动签名，用例 3 对比编译与 eager 数值。
    - 修复构建: 全部 PASS.

运行:
    pytest -sv test_combo_reorder_can_fuse_regression.py
    REPRO_PHYSICAL_NPU=<id> pytest -sv test_combo_reorder_can_fuse_regression.py

注意: 本文件在 import torch/torch_npu 之前设置环境变量, 必须独立进程运行
      (不要与已 import 过 torch_npu 的其它用例同进程混跑).
"""
import os  # noqa: E402

# ---------------------------------------------------------------------------
# 环境必须在 import torch / torch_npu 之前就位
# ---------------------------------------------------------------------------
_PHYSICAL_NPU = os.environ.get("REPRO_PHYSICAL_NPU", "1")
os.environ["ASCEND_VISIBLE_DEVICES"] = _PHYSICAL_NPU
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = _PHYSICAL_NPU
os.environ["NPU_VISIBLE_DEVICES"] = _PHYSICAL_NPU
os.environ["ASCEND_DEVICE_ID"] = "0"
os.environ["DEVICE_ID"] = "0"
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ast  # noqa: E402
import re  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

_CACHE_ROOT = Path(tempfile.gettempdir()) / f"combo_reorder_{os.getpid()}"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(_CACHE_ROOT / "torchinductor")
os.environ["TRITON_CACHE_DIR"] = str(_CACHE_ROOT / "triton")

import pytest  # noqa: E402
import torch  # noqa: E402
import torch_npu  # noqa: E402  # noqa: F401
from torch._inductor.utils import run_and_get_code  # noqa: E402

pytestmark = [pytest.mark.ai_generated]

print(
    f"[combo-reorder] torch={torch.__version__} "
    f"torch_npu={getattr(torch_npu, '__version__', '?')} "
    f"physical_npu={_PHYSICAL_NPU}"
)


def _combo_enabled() -> bool:
    """探测当前 torch_npu 构建的 combo 能力(缺失时给出明确 skip 而非误报).

    探测顺序: 模块属性 -> 源码符号. 兼容 2.10(默认开启型)与 2.13(开关型)两代.
    """
    try:
        import torch_npu._inductor.config as npu_cfg  # noqa: F401
        if hasattr(npu_cfg, "inductor_ascend_linear_mode"):
            # 2.10 反向移植形态: 模块级变量直接控制
            return True
    except Exception:
        pass
    try:
        import torch_npu._inductor  # noqa: F401
        return True
    except Exception:
        return False


def _norm_codes(codes) -> str:
    """统一 run_and_get_code 的返回形态(字符串 / 字符串列表)."""
    if isinstance(codes, str):
        return codes
    if codes and isinstance(codes, (list, tuple)):
        return "\n".join(c for c in codes if isinstance(c, str))
    return ""


# ---------------------------------------------------------------------------
# 被测模型: 三路(多路)归约 -> torch.cat 拼接写入 —— 问题单的图结构形态.
# PR 原始形态为三组 mul+sum 归约; 这里用等价的 sum/max/mean 三路,
# 并保留一个 mul+sum 路以贴近 PR 节选的 "mul 后归约" 形态.
# ---------------------------------------------------------------------------
class _ReductionCat(torch.nn.Module):
    """三路归约输出经 cat 拼接(问题单原始图结构).

    注意 keepdim=True: sum(dim=-1) 默认输出 1D [B], cat(dim=1) 会直接
    IndexError(NPU 实跑教训); keepdim 后各路为 [B,1], cat 得 [B,3].
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = (x * 2.0).sum(dim=-1, keepdim=True)   # 路1: mul+sum(PR 节选同款形态)
        b = x.sum(dim=-1, keepdim=True)           # 路2: sum
        c = x.max(dim=-1, keepdim=True).values    # 路3: max
        return torch.cat([a, b, c], dim=1)


class _PlainCat(torch.nn.Module):
    """对照组: 纯 pointwise + cat, 不含归约 —— 归约/拼接轴体系冲突不存在."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x * 2, x * 3, x * 4], dim=1)


# ===========================================================================
# 官方复现形态: PR 50500 功能验证用例移植(Ascend/pytorch v2.10.0
# test/_inductor/test_combo_kernel_codegen.py
# TestComboKernelNPU.test_reduction_cat_runtime_blocks).
# 两路 mean(dim=[2]) 中间维归约 + reshape [199,640] + 五段 cat;
# 五段才走 ConcatKernel 并保留 strided cat 写入(官方注释原意).
# ===========================================================================
_PR_INPUT_SHAPES = ((199, 10, 6, 64), (199, 10, 10, 64), (199, 640))

# 官方同款编译配置: max_autotune 是 DTS 报错形态的必要条件
# (炸点在 autotune 候选回放阶段).
_PR_CONFIG_PATCH = dict(
    combo_kernels=True,
    max_autotune=True,
    cpp_wrapper=False,
    compile_threads=1,
    force_disable_caches=True,
)


def _pr_reduction_cat(x, y, pad):
    """官方测试同款被测函数(aten 算子显式调用, 保证 dynamo 记录与 PR 一致)."""
    aten = torch.ops.aten
    a = aten.reshape.default(aten.mean.dim(x, [2]), [199, 640])
    b = aten.reshape.default(aten.mean.dim(y, [2]), [199, 640])
    # Five inputs select ConcatKernel and preserve the strided cat writes.
    return a, b, aten.cat.default([pad, a, b, pad, pad], 1)


def _make_pr_inputs():
    """官方同款输入: fp16, 固定种子 CPU Generator, 三输入 (x, y, pad)."""
    generator = torch.Generator().manual_seed(0)
    return tuple(
        torch.randn(shape, dtype=torch.float16, generator=generator).to("npu")
        for shape in _PR_INPUT_SHAPES
    )


def _make_x(shape) -> torch.Tensor:
    """固定种子(CPU Generator)构造输入, 规避 NPU RNG 顺序依赖."""
    generator = torch.Generator(device="cpu").manual_seed(20261128)
    return torch.randn(shape, dtype=torch.float32, generator=generator).npu()


def _compile(model: torch.nn.Module):
    """按问题单场景编译: 默认 Inductor 后端 + fullgraph=True.

    fullgraph 保证图完整进入 Inductor; 默认 max_fusion_rounds=2 含
    reorder 轮(is_reorder_round=True), 即问题单标题所指的触发轨道.
    """
    torch._dynamo.reset()
    return torch.compile(model, backend="inductor", fullgraph=True)


# ===========================================================================
# 用例 1: 主复现(官方 PR 50500 测试移植) —— autotune 预跑不得抛
# TypeError: launcher() missing 'XnBLOCK'
# ===========================================================================
def test_reduction_cat_runtime_blocks():
    """官方复现移植: 两路 mean(dim=[2]) 归约 + reshape [199,640] + 五段 cat,
    config.patch(combo_kernels=True, max_autotune=True).

    缺陷构建(无 can_fuse 二次检查): autotune 预跑报
    TypeError: launcher() missing 1 required positional argument: 'X5BLOCK'
    (病态 kernel 签名含 cat 轴 X5BLOCK, 134 个调优候选只按归约轴提供
    X3BLOCK) -> FAIL; 修复构建: 编译执行成功, 两个归约输出及拼接输出均与
    eager 一致 -> PASS(与 PR 50500 功能验证描述逐项对齐)."""
    if not _combo_enabled():
        pytest.skip("torch_npu combo capability not detected")
    inputs = _make_pr_inputs()
    expected = _pr_reduction_cat(*inputs)

    from torch._inductor import config as inductor_config
    with inductor_config.patch(**_PR_CONFIG_PATCH):
        try:
            actual = torch.compile(
                _pr_reduction_cat, fullgraph=True, dynamic=False
            )(*inputs)
        except TypeError as e:
            # 问题单的报错形态: launcher() missing 1 required positional
            # argument: 'X5BLOCK' —— 签名与调优候选参数空间不一致的铁证.
            pytest.fail(
                f"combo kernel launcher 参数缺失(签名与 autotune 候选不一致), "
                f"疑似 can_fuse 裁决闸缺失回归: {e}"
            )
        except RuntimeError as e:
            # autotuner 预跑把 TypeError 包成 RuntimeError: PreRun [...] 再抛
            # (autotune_continue_on_failure=False 路径, 缺陷构建实测形态),
            # 原始报错文本内嵌其中, 一并按缺陷信号判 FAIL.
            if "X5BLOCK" in str(e) or "launcher()" in str(e):
                pytest.fail(
                    f"combo kernel launcher 参数缺失(签名与 autotune 候选不一致), "
                    f"疑似 can_fuse 裁决闸缺失回归: {e}"
                )
            raise

    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)


# ===========================================================================
# 用例 2: 检查各子核的分块轴、启动网格和运行时参数是否一致
# ===========================================================================
def _dict_fields(node: ast.Dict):
    # 元数据还包含 dtype 等表达式，只对检查所需的字段做字面量求值。
    return {key.value: value for key, value in zip(node.keys, node.values)}


def _check_block_args(fn, meta):
    grid = ast.literal_eval(meta["combo_grid_meta"])
    grids = grid["subkernel_grids"]
    members = meta["combo_subkernel_meta"].elts
    assert grids and len(members) == grid["num_kernels"] == len(grids), fn.name

    expected = []
    for i, (member, axes) in enumerate(zip(members, grids)):
        fields = _dict_fields(member)
        names = ast.literal_eval(fields["axis_names"])
        split = ast.literal_eval(fields["split_axis"])
        blocks = [f"{names[axis].upper()}BLOCK_{i}" for axis in split]
        actual = [block for _, block in axes]
        assert actual == blocks, f"{fn.name} 子核 {i} 网格参数 {actual} 与分块轴 {blocks} 不一致"
        expected.extend(blocks)

    runtime = ast.literal_eval(meta["runtime_block_arg_names"])
    signature = tuple(arg.arg for arg in fn.args.args if arg.annotation is None and "BLOCK" in arg.arg)
    assert expected and signature == runtime == tuple(expected), (
        f"{fn.name} 分块参数不一致，签名 {signature}，运行时 {runtime}，子核 {expected}"
    )


def _check_combo_axes(code):
    checked = []
    for call in ast.walk(ast.parse(code)):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            continue
        if call.func.id != "async_compile_combo":
            continue
        name = ast.literal_eval(call.args[1])
        source = ast.parse(ast.literal_eval(call.args[2]))
        fn = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == name)
        meta = next(
            _dict_fields(kw.value)
            for deco in fn.decorator_list if isinstance(deco, ast.Call)
            for kw in deco.keywords if kw.arg == "inductor_meta"
        )
        _check_block_args(fn, meta)
        checked.append(name)
    assert checked, "未检测到 async_compile_combo 注册的内核，未覆盖分块轴检查"


def test_reduction_cat_no_axis_conflict_in_codegen():
    """用 PR 50500 的归约和五段 cat 图检查 Combo 的分块参数。

    合法的子核也会在归约后按 cat 的行跨度 3200 写回。直接检查各子核的分块轴
    能否按顺序提供网格和启动签名所需的全部 BLOCK 参数，捕获 X5BLOCK 缺失等回归。
    """
    if not _combo_enabled():
        pytest.skip("torch_npu combo capability not detected")
    inputs = _make_pr_inputs()

    from torch._inductor import config as inductor_config
    with inductor_config.patch(**_PR_CONFIG_PATCH):
        torch._dynamo.reset()
        compiled = torch.compile(_pr_reduction_cat, fullgraph=True, dynamic=False)
        _, codes = run_and_get_code(compiled, *inputs)
    code = _norm_codes(codes)

    _check_combo_axes(code)


# ===========================================================================
# 用例 3: 数值/一致性回归 —— 修复后归约拆分与 cat 独立 kernel 均正确
# ===========================================================================
@pytest.mark.parametrize("shape", [(31, 64), (16, 128), (8, 256)])
def test_reduction_cat_numeric_consistency(shape):
    """修复构建回归面: 多 shape 下编译结果与 eager 数值一致(归约拆成
    两个 ComboKernel + cat 独立 pointwise combo, 三路输出全对).

    注意: 小形态(31x64/三段 cat)在缺陷构建上也不触发(问题版本实跑校准),
    本用例不承载缺陷复现职责 —— 复现由用例 1/2 的官方 PR 50500 形态承担,
    此处仅是修复构建的数值回归面."""
    if not _combo_enabled():
        pytest.skip("torch_npu combo capability not detected")
    model = _ReductionCat().npu().eval()
    x = _make_x(shape)
    ref = model(x)
    compiled = _compile(model)
    out = compiled(x)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-4, atol=1e-4)


# ===========================================================================
# 用例 4: 动作 2 回归 —— rev(翻转)必须 fallback, 不得融进 Triton kernel
# ===========================================================================
def test_rev_falls_back_in_codegen():
    """缺陷构建: prims.rev.default 被移出 FALLBACK_LIST, 负步长融进
    slice/clone Triton kernel(GM 源 stride=[-256,1]), 破坏 NPU tile 正向
    搬运快速路径 -> BF16 [4,100000,256] 劣化 33.86 倍;
    修复构建: 生成代码必须含 torch.ops.prims.rev.default fallback 调用
    (wrapper 先 fallback 得到已翻转的连续 buffer, 后续融合 kernel 正向
    连续读取) -> PASS."""
    if not _combo_enabled():
        pytest.skip("torch_npu combo capability not detected")

    class _RevSliceClone(torch.nn.Module):
        """rev -> slice -> clone -> relu: PR 回归测试同款链."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = torch.flip(x, dims=[1])
            z = y[:, :512]
            w = z.contiguous() if not z.is_contiguous() else z.clone()
            return torch.relu(w)

    model = _RevSliceClone().npu().eval()
    generator = torch.Generator(device="cpu").manual_seed(20261128)
    x = torch.randn((4, 1024, 256), dtype=torch.float32, generator=generator).npu()
    compiled = _compile(model)
    _, codes = run_and_get_code(compiled, x)
    code = _norm_codes(codes)
    assert code, "生成代码为空"

    # 修复判别: wrapper 中必须存在 rev 的 fallback 外部调用;
    # 若 rev 被融进 Triton kernel, 生成代码将不含该外部调用(缺陷态).
    has_rev_fallback = (
        re.search(r"torch\.ops\.prims\.rev", code) is not None
        or "prims.rev" in code
    )
    assert has_rev_fallback, (
        "生成代码中未发现 prims.rev fallback 调用, 疑似 rev 被移出 "
        "FALLBACK_LIST 回归(负步长破坏 NPU 正向搬运, 33.86 倍劣化)"
    )

    # 数值回归: 翻转-切片-clone-relu 链的编译结果与 eager 一致.
    ref = model(x)
    out = compiled(x)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


# ===========================================================================
# 用例 5: 动作 2 性能门禁 —— rev fallback 后 compiled 不应显著慢于 eager
# ===========================================================================
@pytest.mark.skip(reason="性能门禁需在固定物理 NPU 上以基准模式运行, 默认跳过")
def test_rev_perf_gate():
    """rev 性能门禁(默认 skip, 需显式启用):
    compiled 中位数 < eager 中位数(PR 实测修复前 compiled 18578us vs
    eager 548us 劣化 33.86 倍; 纯数值对拍挡不住性能劣化, 必须性能断言)."""
    import time

    class _RevBig(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.flip(x, dims=[1])

    model = _RevBig().npu().eval()
    generator = torch.Generator(device="cpu").manual_seed(20261128)
    x = torch.randn((4, 100000, 256), dtype=torch.bfloat16, generator=generator).npu()
    ref = model(x)

    compiled = _compile(model)
    _ = compiled(x)  # 预热

    def _bench(fn, iters=5):
        times = []
        for _ in range(iters):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            _ = fn(x)
            torch.npu.synchronize()
            times.append((time.perf_counter() - t0) * 1e6)
        times.sort()
        return times[len(times) // 2]

    eager_us = _bench(model)
    compiled_us = _bench(compiled)
    assert compiled_us < eager_us, (
        f"rev fallback 缺失的性能回归信号: compiled={compiled_us:.0f}us "
        f">= eager={eager_us:.0f}us"
    )
    # 数值仍需一致
    torch.testing.assert_close(compiled(x).float(), ref.float(), rtol=1e-2, atol=1e-2)


# ===========================================================================
# 用例 6: 对照组 —— 纯 pointwise + cat(无归约)不受 can_fuse 恢复影响
# ===========================================================================
def test_plain_pointwise_cat_baseline():
    """对照组: 无归约的 pointwise+cat 融合在修复前后行为不变(不应因
    can_fuse 恢复而错误拒绝合法融合 —— 防止修复矫枉过正)."""
    if not _combo_enabled():
        pytest.skip("torch_npu combo capability not detected")
    model = _PlainCat().npu().eval()
    x = _make_x((64, 32))
    ref = model(x)
    compiled = _compile(model)
    out = compiled(x)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
