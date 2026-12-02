---
title: NPU 归约 codegen 回退的触发条件与修复
---

# NPU 归约 codegen 回退的触发条件与修复

把连续 FP16 输入视为 `[400, 4, 8192]`，沿末维做 LayerNorm，每行的 8192 个样本产生一份均值和方差，再读入这一行完成归一化。基线能返回正确结果，但 NPU 原生 kernel 的第二个归约循环多缩进了一层。调度器捕获生成异常后改走上游 Triton codegen，最终 `output_code.py` 中看到的是一维 `Grid1D` kernel。PR #50782 在 NPU 端修正归约代码生成，使这个例子恢复为 `GridNpu`。[PR #50782][pr] · [调度器的异常回退入口][scheduler]

以下对比固定在基线 `0198c30dd1` 和 PR 提交 `36377c94dd`。LayerNorm 片段来自 Ascend 950 的实际编译。索引、布局、写回和 persistent combine 另用这两个提交的 codegen 方法在受控输入下回放，以便单独观察每项修改。[基线 codegen][base]

## LayerNorm epilogue 多缩进一层

原生 kernel 把外层分成批次轴 `y0` 和组轴 `x1`，归约轴是 `r2`。组数恰好是 4，`X1BLOCK_SUB=4` 一次覆盖全部组，metadata 中的 `no_loop_axis=[1]` 对应 `x1`。因此，外层只有 `for loop_y0`。下面是基线在回退前生成的原生 DSL 摘录，保留了原始缩进。前三行恢复统计量的输出形状，接下来应该开始第二遍 `r2` 遍历。

```python
        tmp4 = tmp5.reshape(Y0BLOCK_SUB, X1BLOCK_SUB, 1)
        tmp8 = tmp6.reshape(Y0BLOCK_SUB, X1BLOCK_SUB, 1)
        tmp9 = tmp7.reshape(Y0BLOCK_SUB, X1BLOCK_SUB, 1)
            for loop_r2 in range(loops_r2):
                r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[None,None,:]
```

Python 解析到这个 `for` 就报 `IndentationError: unexpected indent`。过去的 `codegen_body()` 用前面有几个轴来决定 epilogue 应恢复几层缩进，把 `x1` 也算成了循环。现在第一遍生成代码时，只在真正进入循环的地方记录轴符号。第二遍统计当前位置之前实际发出过的循环，再恢复相应缩进。PR 在同一输入上生成如下 DSL。[epilogue 循环深度][depth]

```python
        tmp4 = tmp5.reshape(Y0BLOCK_SUB, X1BLOCK_SUB, 1)
        tmp8 = tmp6.reshape(Y0BLOCK_SUB, X1BLOCK_SUB, 1)
        tmp9 = tmp7.reshape(Y0BLOCK_SUB, X1BLOCK_SUB, 1)
        for loop_r2 in range(loops_r2):
            r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[None,None,:]
```

## 移除全有效轴后，LayerNorm 的 mask 需要广播

只修正缩进，Triton 就会编译到第一遍统计循环中的这条原始语句。`r2_mask` 约束列，`y0_mask` 约束批次，两者组合的形状是 `[Y0BLOCK_SUB, 1, R2BLOCK_SUB]`。`x1` 整轴有效，因此没有对应的 `x1_mask`。

```python
            tmp4_mean = tl.where(tl.reshape((r2_mask & y0_mask), [Y0BLOCK_SUB, X1BLOCK_SUB, R2BLOCK_SUB]), tmp4_mean_next, tmp4_mean)
```

目标形状的中间一维是 4，`tl.reshape` 无法把一个布尔值复制给四个组。对捕获的基线 kernel 只改缩进后，Triton 在生成 TTIR 时报告 `reshape() cannot change total number of elements in tensor`。继续把这组三条状态更新的 mask 扩展改为 `tl.broadcast_to`，同一 kernel 成功生成 TTIR。PR 将此规则用于只有一个归约轴的 reduction，包括带循环的路径。下面是修复后设备 DSL 中的 mean 更新，m2 和 weight 使用相同广播方式。[单轴 mask 的生成条件][broadcast]

```python
            tmp4_mean = tl.where(tl.broadcast_to((r2_mask & y0_mask), [Y0BLOCK_SUB, X1BLOCK_SUB, R2BLOCK_SUB]), tmp4_mean_next, tmp4_mean)
```

基线实际执行的 `Grid1D` kernel 已经把外层展平成行号 `x0`。其 load 使用下面的二维寻址，所以最终的 fallback DSL 看不到原生 kernel 中的非法 `reshape`。

```python
        tmp0 = tl.load(in_ptr0 + (r0_1 + 8192*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
```

修复版的完整 LayerNorm 直接在 `GridNpu` 上通过了 eager 精度对照，原生 load 的三轴地址为 `r2 + 8192*x1 + 32768*y0`。

## Store 索引剪枝后仍引用已删除的父轴

在循环轴展开过程中，同一父轴可能有两种等价索引。源码回放给父轴 `x0` 提供了 `3*x1 + x2` 和 `4*x3 + x4` 两个候选。load 使用第一种展开，store 起初仍使用 `x0`。候选尚有歧义时，codegen 会保护 store 索引。剪掉未使用的 `x3` 和 `x4` 后，这个歧义已经消失。

| 剪枝结束时的回放结果 | 基线 | PR #50782 |
| --- | --- | --- |
| 存活的轴 | `x1, x2` | `x1, x2` |
| load 索引 | `3*x1 + x2` | `3*x1 + x2` |
| store 索引 | `x0` | `3*x1 + x2` |
| 索引中未定义的轴 | `x0` | ∅ |

问题出现在 DSL 生成之前，原始证据是 store 的索引表达式和存活轴集合。`decide_codegen_dims_in_kernel()` 现在在 `_remove_unused_dim_up_axes()` 之后再做一遍 `_substitute_schedule_indexing()`，把 store 改写为唯一剩余的候选，再记录 store 索引并移除父轴。[索引剪枝与二次替换][index]

## 多轴 Welford 过早合并了广播所需的维度

考虑保留 `x0`、归约 `r1,r2` 的输入。源码回放将三个 tile 宽度设为 `(2, 3, 5)`，输入值是需要沿 R 轴广播的 `[2, 1, 1]`。基线先把两条 R 轴的长度相乘，生成如下 DSL。按这条指令在 CPU 上回放，就是把三维输入直接广播到二维 `[2, 15]`，在第一步就因目标秩过小失败。

```python
tmp1 = tl.broadcast_to(input0, [X0BLOCK_SUB, R2BLOCK_SUB * R1BLOCK_SUB])
```

PR 对连续多 R 轴的 `welford_reduce` 和 `welford_combine` 先使用输入的轴布局。决定是否广播、生成 `tl.broadcast_to` 时使用同一形状。先扩展成 `[2, 3, 5]`，再把 R 轴合为 `[2, 15]` 供累加器使用。源码回放得到以下两行。[广播布局的选择][layout]

```python
tmp1 = tl.broadcast_to(input0, [X0BLOCK_SUB, R1BLOCK_SUB, R2BLOCK_SUB])
tmp2 = tl.reshape(tmp1, [X0BLOCK_SUB, R2BLOCK_SUB * R1BLOCK_SUB])
```

当保留轴夹在两个 R 轴中间时，还要保证“判断需要广播的形状”和“实际发给 `tl.broadcast_to` 的形状”相同。对 `(r0, x1, r2)`，原来的判断使用三轴形状，生成指令却使用展平后的长度。回放中输入为 `[1, 3, 1]`，原始广播试图直接得到 `[30]`。

```python
tmp1 = tl.broadcast_to(input0, [R0BLOCK_SUB* X1BLOCK_SUB* R2BLOCK_SUB])
```

PR 直接从 `broadcast_shape` 生成广播指令，该步在相同输入上得到 `[2, 3, 5]`。

```python
tmp1 = tl.broadcast_to(input0, [R0BLOCK_SUB, X1BLOCK_SUB, R2BLOCK_SUB])
```

对前面的连续 R 轴 `(x0, r1, r2)`，写回还要恢复两条 R 轴各自的单元素维。基线 DSL 的结果形状是 `[2, 1, 1]`，但 codegen 为三份结果记录的 shape 都是 `[2, 1]`。PR 按原始轴顺序推导输出 shape，looped Welford 的 m2 和 weight 复用 mean 的结果形状。全归约会将标量提升为 `[1]`，回放也检查了这个特例。[Welford 结果元数据][results]

## 多层 R 循环把逐点写回和最终归约放错位置

含两个 R 循环的融合 kernel 同时产生逐点输出和一个最终归约。逐点值属于当前 tile，需要在索引仍有效时写回。最终归约要等两层循环全部结束。下面摘自 `codegen_body()` 的受控回放，其中 `load`、`store_point` 和 `combine` 是测试函数。基线发出的循环如下。

```python
acc = zeros()
for loop_r0 in range(loops_r0):
    r0_index = loop_r0
    for loop_r1 in range(loops_r1):
        r1_index = loop_r1
        value = load(r0_index, r1_index)
        point = value + 1
        acc = update(acc, value)
    store_reduction(final)
    store_point(r0_index, r1_index, point)
```

初始化代码被写出后，`prefix` 缓冲区就被清空。基线在递归到内层时再次检查该缓冲区，误判了负责最终合并的循环。这个例子实际在 `store_reduction(final)` 处触发 `NameError`。只保留逐点输出的对照里，`2 × 3` 次遍历只写了 2 个点。

PR 在递归前确定最外层 R 循环是否负责最终合并。looped 路径在当前 tile 写出逐点结果，persistent 多轴归约保留延后写回的处理。相同回放生成下面的循环，`0…5` 六个输入位置均有写回，归约结果只写一次，值为 15。[逐点写回与最外层 R 循环][store]

```python
acc = zeros()
for loop_r0 in range(loops_r0):
    r0_index = loop_r0
    for loop_r1 in range(loops_r1):
        r1_index = loop_r1
        value = load(r0_index, r1_index)
        point = value + 1
        acc = update(acc, value)
        store_point(r0_index, r1_index, point)
final = combine(acc)
store_reduction(final)
```

## Persistent 归约遇到 welford_combine 直接抛错

分块统计在下一阶段需要合并各块的均值 `mean`、中心化平方差之和 `m2` 和样本数 `weight`。当该阶段走 persistent reduction 时，基线在 `reduction()` 中直接抛出下面的异常，失败发生在生成 combine DSL 之前。

```text
RuntimeError: assert False, welford_combine and is not supported now..
```

PR 将三份已按 mask 处理的输入交给 NPU 的 `triton_helpers.welford`，沿实际归约维合并，给三个输出记录结果 mask 并恢复结果形状。后处理判定同时识别 `welford_reduce` 和 `welford_combine`。在保留 `x0`、沿第 1 维合并的源码回放中，这个分支生成了如下 DSL。[persistent combine][combine] · [归约后处理判定][epilogue]

```python
tmp1, tmp5, tmp6 = triton_helpers.welford(tmp2, tmp3, tmp4, 1)
tmp1 = tmp1.reshape(X0BLOCK_SUB, 1)
tmp5 = tmp5.reshape(X0BLOCK_SUB, 1)
tmp6 = tmp6.reshape(X0BLOCK_SUB, 1)
```

## 验证与复现

2026-12-02 的设备回归使用 Ascend 950、PyTorch 2.13.0、torch_npu 2.13.0.dev20261129 和 Triton 3.6.0，共 9 个用例通过。测试同时断言生成代码走 `GridNpu` 并与 eager 比较。[LayerNorm 与普通归约测试][test-ln] · [BatchNorm 多轴测试][test-bn]

| 设备用例 | 覆盖范围 | 结果 |
| --- | --- | --- |
| FP16 LayerNorm | `(400,4,8192)`、`(400,8,8192)`、含尾块的 `(397,4,8201)` 和 `(124,8,8192)` | 4/4 通过，`atol=rtol=1e-3` |
| FP32 mean 后逐点写回 | `x - x.mean(-1, keepdim=True)`，输入 `(400,4,8192)` | 1/1 通过，`atol=rtol=1e-5` |
| FP32 训练态 BatchNorm | `(32,64,56,56)`、`(16,256,56,56)`，每种 shape 各测 Welford 开、关 | 4/4 通过，`atol=1e-5`、`rtol=1e-3` |

源码回放另覆盖 1 个索引剪枝用例、20 组布局和 3 种写回场景，其中 16 组布局还核对了实际输出与元数据的 shape。persistent combine 的独立证据是上面的异常与生成语句，其设备数值未单独验证。在已配置 CANN、torch_npu 加载自该 PR 的环境中，从 Ascend/pytorch 根目录运行设备回归。

```bash
export PYTHONPATH="$PWD/test${PYTHONPATH:+:$PYTHONPATH}"
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_SPLIT_REDUCTIONS=1
python -m pytest -q test/_inductor/test_no_loop_axis_reduction_codegen.py test/_inductor/test_var_mean.py \
  -k 'TestNoLoopAxisReductionCodegen or batch_norm_multi_axis_reduction_codegen'
```

[pr]: https://gitcode.com/Ascend/pytorch/merge_requests/50782
[base]: https://gitcode.com/Ascend/pytorch/blob/0198c30dd1d65b6170f45842f303da447ac2b24b/torch_npu/_inductor/codegen/triton.py#L4274
[scheduler]: https://gitcode.com/luqichao/pytorch_new/blob/36377c94dd9bd800e69c2f9281aca582b70b68bb/torch_npu/_inductor/codegen/npu_combined_scheduling.py#L182
[depth]: https://gitcode.com/luqichao/pytorch_new/blob/36377c94dd9bd800e69c2f9281aca582b70b68bb/torch_npu/_inductor/codegen/triton.py#L3127
[broadcast]: https://gitcode.com/luqichao/pytorch_new/blob/36377c94dd9bd800e69c2f9281aca582b70b68bb/torch_npu/_inductor/codegen/triton.py#L4537
[index]: https://gitcode.com/luqichao/pytorch_new/blob/36377c94dd9bd800e69c2f9281aca582b70b68bb/torch_npu/_inductor/codegen/triton.py#L1245
[layout]: https://gitcode.com/luqichao/pytorch_new/blob/36377c94dd9bd800e69c2f9281aca582b70b68bb/torch_npu/_inductor/codegen/triton.py#L4294
[results]: https://gitcode.com/luqichao/pytorch_new/blob/36377c94dd9bd800e69c2f9281aca582b70b68bb/torch_npu/_inductor/codegen/triton.py#L4200
[store]: https://gitcode.com/luqichao/pytorch_new/blob/36377c94dd9bd800e69c2f9281aca582b70b68bb/torch_npu/_inductor/codegen/triton.py#L2833
[combine]: https://gitcode.com/luqichao/pytorch_new/blob/36377c94dd9bd800e69c2f9281aca582b70b68bb/torch_npu/_inductor/codegen/triton.py#L4754
[epilogue]: https://gitcode.com/luqichao/pytorch_new/blob/36377c94dd9bd800e69c2f9281aca582b70b68bb/torch_npu/_inductor/codegen/triton.py#L1086
[test-ln]: https://gitcode.com/luqichao/pytorch_new/blob/36377c94dd9bd800e69c2f9281aca582b70b68bb/test/_inductor/test_no_loop_axis_reduction_codegen.py#L28
[test-bn]: https://gitcode.com/luqichao/pytorch_new/blob/36377c94dd9bd800e69c2f9281aca582b70b68bb/test/_inductor/test_var_mean.py#L305
