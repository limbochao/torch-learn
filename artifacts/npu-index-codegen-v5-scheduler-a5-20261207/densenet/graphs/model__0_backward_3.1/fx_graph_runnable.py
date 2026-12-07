
import os
os.environ['TRITON_STORE_BINARY_ONLY'] = '0'
os.environ['TORCH_COMPILE_DEBUG'] = '1'
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy'
os.environ['TRITON_CACHE_DIR'] = '/home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/triton'
os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '1'
os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'default'
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '1'
os.environ.pop('TORCHDYNAMO_REPRO_AFTER', None)
os.environ.pop('TORCHDYNAMO_REPRO_LEVEL', None)

import torch
from torch import tensor, device
import torch.fx as fx
from torch._dynamo.testing import rand_strided
from math import inf
import torch._inductor.inductor_prims



import torch._dynamo.config
import torch._inductor.config
import torch._functorch.config
import torch.fx.experimental._config

torch._inductor.config.post_grad_fusion_options = {'fav3_partition': {}}
torch._inductor.config.loop_reindexing_after_fusion = False
torch._inductor.config.aten_distributed_optimizations.collective_estimator = 'benchmark'
torch._inductor.config.aten_distributed_optimizations.compute_estimator = 'benchmark'
torch._inductor.config.aten_distributed_optimizations.enable_fusion_regions = False
torch._inductor.config.aten_distributed_optimizations.pre_bucketing_fsdp_collectives = False
torch._inductor.config.compile_threads = 1
torch._inductor.config.comprehensive_padding = False
torch._inductor.config.cpp.march = ''
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.triton.cudagraph_trees = False
torch._inductor.config.triton.coalesce_tiling_analysis = False
torch._inductor.config.triton.mix_order_reduction = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.unroll_reductions_threshold = 8
torch._inductor.config.triton.store_cubin = False
torch._inductor.config.deterministic = False
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.debug_partitioner = False
torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access = True
torch._functorch.config.unlift_effect_tokens = False
torch._functorch.config.selective_decompose = False



isolate_fails_code_str = None





if "__compile_source__" in globals():
    import inspect as __after_aot_inspect
    import linecache as __after_aot_linecache
    __after_aot_filename = __after_aot_inspect.currentframe().f_code.co_filename
    __after_aot_linecache.cache[__after_aot_filename] = (
        len(__compile_source__),
        None,
        __compile_source__.splitlines(True),
        __after_aot_filename,
    )
# torch version: 2.13.0+cpu
# torch cuda version: None
# torch git version: cf30153c4c131c8164ee7798e5022d810682e2cb


# torch.cuda.is_available()==False, no GPU info collected
torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.reset_table()

from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()



    def forward(self, primals_1, primals_2, primals_3, primals_4, primals_6, primals_7, primals_8, primals_9, primals_11, primals_12, primals_13, primals_14, primals_16, primals_17, primals_18, primals_19, primals_21, primals_22, primals_23, primals_24, primals_26, primals_27, primals_28, primals_29, primals_31, primals_32, primals_33, primals_34, primals_36, primals_37, primals_38, primals_39, primals_41, primals_42, primals_43, primals_44, primals_46, primals_47, primals_48, primals_49, primals_51, primals_52, primals_53, primals_54, primals_56, primals_57, primals_58, primals_59, primals_61, primals_62, primals_63, primals_64, primals_66, primals_67, primals_68, primals_69, primals_71, primals_72, primals_73, primals_74, primals_76, primals_77, primals_78, primals_79, primals_81, primals_82, primals_83, primals_84, primals_86, primals_87, primals_88, primals_89, primals_91, relu, convolution, relu_1, cat, relu_2, convolution_2, avg_pool2d, relu_3, convolution_3, relu_4, cat_1, relu_5, convolution_5, relu_6, cat_2, relu_7, convolution_7, relu_8, cat_3, relu_9, convolution_9, relu_10, cat_4, relu_11, convolution_11, relu_12, cat_5, relu_13, convolution_13, relu_14, cat_6, relu_15, convolution_15, avg_pool2d_1, relu_16, convolution_16, relu_17, tangents_1):
        slice_1 = torch.ops.aten.slice.Tensor(tangents_1, 1, 0, 16)
        slice_2 = torch.ops.aten.slice.Tensor(tangents_1, 1, 16, 104);  tangents_1 = None
        convolution_backward = torch.ops.aten.convolution_backward.default(slice_1, relu_17, primals_91, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_1 = primals_91 = None
        getitem = convolution_backward[0]
        getitem_1 = convolution_backward[1];  convolution_backward = None
        le = torch.ops.aten.le.Scalar(relu_17, 0);  relu_17 = None
        full_default = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(le, full_default, getitem);  le = getitem = None
        add_34 = torch.ops.aten.add.Tensor(primals_88, 1e-05);  primals_88 = None
        rsqrt = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(primals_87, 0);  primals_87 = None
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(unsqueeze_144, 2);  unsqueeze_144 = None
        unsqueeze_146 = torch.ops.aten.unsqueeze.default(unsqueeze_145, 3);  unsqueeze_145 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(where, [0, 2, 3])
        sub_18 = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_146);  convolution_16 = unsqueeze_146 = None
        mul_54 = torch.ops.aten.mul.Tensor(where, sub_18);  sub_18 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(mul_54, [0, 2, 3]);  mul_54 = None
        mul_59 = torch.ops.aten.mul.Tensor(rsqrt, primals_89);  primals_89 = None
        unsqueeze_153 = torch.ops.aten.unsqueeze.default(mul_59, 0);  mul_59 = None
        unsqueeze_154 = torch.ops.aten.unsqueeze.default(unsqueeze_153, 2);  unsqueeze_153 = None
        unsqueeze_155 = torch.ops.aten.unsqueeze.default(unsqueeze_154, 3);  unsqueeze_154 = None
        mul_60 = torch.ops.aten.mul.Tensor(where, unsqueeze_155);  where = unsqueeze_155 = None
        mul_61 = torch.ops.aten.mul.Tensor(sum_2, rsqrt);  sum_2 = rsqrt = None
        convolution_backward_1 = torch.ops.aten.convolution_backward.default(mul_60, relu_16, primals_86, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_60 = primals_86 = None
        getitem_3 = convolution_backward_1[0]
        getitem_4 = convolution_backward_1[1];  convolution_backward_1 = None
        le_1 = torch.ops.aten.le.Scalar(relu_16, 0);  relu_16 = None
        where_1 = torch.ops.aten.where.self(le_1, full_default, getitem_3);  le_1 = getitem_3 = None
        add_32 = torch.ops.aten.add.Tensor(primals_83, 1e-05);  primals_83 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(primals_82, 0);  primals_82 = None
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(unsqueeze_156, 2);  unsqueeze_156 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(unsqueeze_157, 3);  unsqueeze_157 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(where_1, [0, 2, 3])
        sub_19 = torch.ops.aten.sub.Tensor(avg_pool2d_1, unsqueeze_158);  avg_pool2d_1 = unsqueeze_158 = None
        mul_62 = torch.ops.aten.mul.Tensor(where_1, sub_19);  sub_19 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(mul_62, [0, 2, 3]);  mul_62 = None
        mul_67 = torch.ops.aten.mul.Tensor(rsqrt_1, primals_84);  primals_84 = None
        unsqueeze_165 = torch.ops.aten.unsqueeze.default(mul_67, 0);  mul_67 = None
        unsqueeze_166 = torch.ops.aten.unsqueeze.default(unsqueeze_165, 2);  unsqueeze_165 = None
        unsqueeze_167 = torch.ops.aten.unsqueeze.default(unsqueeze_166, 3);  unsqueeze_166 = None
        mul_68 = torch.ops.aten.mul.Tensor(where_1, unsqueeze_167);  where_1 = unsqueeze_167 = None
        mul_69 = torch.ops.aten.mul.Tensor(sum_4, rsqrt_1);  sum_4 = rsqrt_1 = None
        add_38 = torch.ops.aten.add.Tensor(slice_2, mul_68);  slice_2 = mul_68 = None
        avg_pool2d_backward = torch.ops.aten.avg_pool2d_backward.default(add_38, convolution_15, [2, 2], [2, 2], [0, 0], False, True, None);  add_38 = convolution_15 = None
        convolution_backward_2 = torch.ops.aten.convolution_backward.default(avg_pool2d_backward, relu_15, primals_81, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  avg_pool2d_backward = primals_81 = None
        getitem_6 = convolution_backward_2[0]
        getitem_7 = convolution_backward_2[1];  convolution_backward_2 = None
        le_2 = torch.ops.aten.le.Scalar(relu_15, 0);  relu_15 = None
        where_2 = torch.ops.aten.where.self(le_2, full_default, getitem_6);  le_2 = getitem_6 = None
        add_30 = torch.ops.aten.add.Tensor(primals_78, 1e-05);  primals_78 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        unsqueeze_168 = torch.ops.aten.unsqueeze.default(primals_77, 0);  primals_77 = None
        unsqueeze_169 = torch.ops.aten.unsqueeze.default(unsqueeze_168, 2);  unsqueeze_168 = None
        unsqueeze_170 = torch.ops.aten.unsqueeze.default(unsqueeze_169, 3);  unsqueeze_169 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(where_2, [0, 2, 3])
        sub_20 = torch.ops.aten.sub.Tensor(cat_6, unsqueeze_170);  cat_6 = unsqueeze_170 = None
        mul_70 = torch.ops.aten.mul.Tensor(where_2, sub_20);  sub_20 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(mul_70, [0, 2, 3]);  mul_70 = None
        mul_75 = torch.ops.aten.mul.Tensor(rsqrt_2, primals_79);  primals_79 = None
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(mul_75, 0);  mul_75 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(unsqueeze_177, 2);  unsqueeze_177 = None
        unsqueeze_179 = torch.ops.aten.unsqueeze.default(unsqueeze_178, 3);  unsqueeze_178 = None
        mul_76 = torch.ops.aten.mul.Tensor(where_2, unsqueeze_179);  where_2 = unsqueeze_179 = None
        mul_77 = torch.ops.aten.mul.Tensor(sum_6, rsqrt_2);  sum_6 = rsqrt_2 = None
        slice_3 = torch.ops.aten.slice.Tensor(mul_76, 1, 0, 16)
        slice_4 = torch.ops.aten.slice.Tensor(mul_76, 1, 16, 176);  mul_76 = None
        convolution_backward_3 = torch.ops.aten.convolution_backward.default(slice_3, relu_14, primals_76, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_3 = primals_76 = None
        getitem_9 = convolution_backward_3[0]
        getitem_10 = convolution_backward_3[1];  convolution_backward_3 = None
        le_3 = torch.ops.aten.le.Scalar(relu_14, 0);  relu_14 = None
        where_3 = torch.ops.aten.where.self(le_3, full_default, getitem_9);  le_3 = getitem_9 = None
        add_28 = torch.ops.aten.add.Tensor(primals_73, 1e-05);  primals_73 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(primals_72, 0);  primals_72 = None
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(unsqueeze_180, 2);  unsqueeze_180 = None
        unsqueeze_182 = torch.ops.aten.unsqueeze.default(unsqueeze_181, 3);  unsqueeze_181 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(where_3, [0, 2, 3])
        sub_21 = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_182);  convolution_13 = unsqueeze_182 = None
        mul_78 = torch.ops.aten.mul.Tensor(where_3, sub_21);  sub_21 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(mul_78, [0, 2, 3]);  mul_78 = None
        mul_83 = torch.ops.aten.mul.Tensor(rsqrt_3, primals_74);  primals_74 = None
        unsqueeze_189 = torch.ops.aten.unsqueeze.default(mul_83, 0);  mul_83 = None
        unsqueeze_190 = torch.ops.aten.unsqueeze.default(unsqueeze_189, 2);  unsqueeze_189 = None
        unsqueeze_191 = torch.ops.aten.unsqueeze.default(unsqueeze_190, 3);  unsqueeze_190 = None
        mul_84 = torch.ops.aten.mul.Tensor(where_3, unsqueeze_191);  where_3 = unsqueeze_191 = None
        mul_85 = torch.ops.aten.mul.Tensor(sum_8, rsqrt_3);  sum_8 = rsqrt_3 = None
        convolution_backward_4 = torch.ops.aten.convolution_backward.default(mul_84, relu_13, primals_71, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_84 = primals_71 = None
        getitem_12 = convolution_backward_4[0]
        getitem_13 = convolution_backward_4[1];  convolution_backward_4 = None
        le_4 = torch.ops.aten.le.Scalar(relu_13, 0);  relu_13 = None
        where_4 = torch.ops.aten.where.self(le_4, full_default, getitem_12);  le_4 = getitem_12 = None
        add_26 = torch.ops.aten.add.Tensor(primals_68, 1e-05);  primals_68 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        unsqueeze_192 = torch.ops.aten.unsqueeze.default(primals_67, 0);  primals_67 = None
        unsqueeze_193 = torch.ops.aten.unsqueeze.default(unsqueeze_192, 2);  unsqueeze_192 = None
        unsqueeze_194 = torch.ops.aten.unsqueeze.default(unsqueeze_193, 3);  unsqueeze_193 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(where_4, [0, 2, 3])
        sub_22 = torch.ops.aten.sub.Tensor(cat_5, unsqueeze_194);  cat_5 = unsqueeze_194 = None
        mul_86 = torch.ops.aten.mul.Tensor(where_4, sub_22);  sub_22 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(mul_86, [0, 2, 3]);  mul_86 = None
        mul_91 = torch.ops.aten.mul.Tensor(rsqrt_4, primals_69);  primals_69 = None
        unsqueeze_201 = torch.ops.aten.unsqueeze.default(mul_91, 0);  mul_91 = None
        unsqueeze_202 = torch.ops.aten.unsqueeze.default(unsqueeze_201, 2);  unsqueeze_201 = None
        unsqueeze_203 = torch.ops.aten.unsqueeze.default(unsqueeze_202, 3);  unsqueeze_202 = None
        mul_92 = torch.ops.aten.mul.Tensor(where_4, unsqueeze_203);  where_4 = unsqueeze_203 = None
        mul_93 = torch.ops.aten.mul.Tensor(sum_10, rsqrt_4);  sum_10 = rsqrt_4 = None
        add_42 = torch.ops.aten.add.Tensor(slice_4, mul_92);  slice_4 = mul_92 = None
        slice_5 = torch.ops.aten.slice.Tensor(add_42, 1, 0, 16)
        slice_6 = torch.ops.aten.slice.Tensor(add_42, 1, 16, 160);  add_42 = None
        convolution_backward_5 = torch.ops.aten.convolution_backward.default(slice_5, relu_12, primals_66, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_5 = primals_66 = None
        getitem_15 = convolution_backward_5[0]
        getitem_16 = convolution_backward_5[1];  convolution_backward_5 = None
        le_5 = torch.ops.aten.le.Scalar(relu_12, 0);  relu_12 = None
        where_5 = torch.ops.aten.where.self(le_5, full_default, getitem_15);  le_5 = getitem_15 = None
        add_24 = torch.ops.aten.add.Tensor(primals_63, 1e-05);  primals_63 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        unsqueeze_204 = torch.ops.aten.unsqueeze.default(primals_62, 0);  primals_62 = None
        unsqueeze_205 = torch.ops.aten.unsqueeze.default(unsqueeze_204, 2);  unsqueeze_204 = None
        unsqueeze_206 = torch.ops.aten.unsqueeze.default(unsqueeze_205, 3);  unsqueeze_205 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(where_5, [0, 2, 3])
        sub_23 = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_206);  convolution_11 = unsqueeze_206 = None
        mul_94 = torch.ops.aten.mul.Tensor(where_5, sub_23);  sub_23 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(mul_94, [0, 2, 3]);  mul_94 = None
        mul_99 = torch.ops.aten.mul.Tensor(rsqrt_5, primals_64);  primals_64 = None
        unsqueeze_213 = torch.ops.aten.unsqueeze.default(mul_99, 0);  mul_99 = None
        unsqueeze_214 = torch.ops.aten.unsqueeze.default(unsqueeze_213, 2);  unsqueeze_213 = None
        unsqueeze_215 = torch.ops.aten.unsqueeze.default(unsqueeze_214, 3);  unsqueeze_214 = None
        mul_100 = torch.ops.aten.mul.Tensor(where_5, unsqueeze_215);  where_5 = unsqueeze_215 = None
        mul_101 = torch.ops.aten.mul.Tensor(sum_12, rsqrt_5);  sum_12 = rsqrt_5 = None
        convolution_backward_6 = torch.ops.aten.convolution_backward.default(mul_100, relu_11, primals_61, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_100 = primals_61 = None
        getitem_18 = convolution_backward_6[0]
        getitem_19 = convolution_backward_6[1];  convolution_backward_6 = None
        le_6 = torch.ops.aten.le.Scalar(relu_11, 0);  relu_11 = None
        where_6 = torch.ops.aten.where.self(le_6, full_default, getitem_18);  le_6 = getitem_18 = None
        add_22 = torch.ops.aten.add.Tensor(primals_58, 1e-05);  primals_58 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_22);  add_22 = None
        unsqueeze_216 = torch.ops.aten.unsqueeze.default(primals_57, 0);  primals_57 = None
        unsqueeze_217 = torch.ops.aten.unsqueeze.default(unsqueeze_216, 2);  unsqueeze_216 = None
        unsqueeze_218 = torch.ops.aten.unsqueeze.default(unsqueeze_217, 3);  unsqueeze_217 = None
        sum_13 = torch.ops.aten.sum.dim_IntList(where_6, [0, 2, 3])
        sub_24 = torch.ops.aten.sub.Tensor(cat_4, unsqueeze_218);  cat_4 = unsqueeze_218 = None
        mul_102 = torch.ops.aten.mul.Tensor(where_6, sub_24);  sub_24 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(mul_102, [0, 2, 3]);  mul_102 = None
        mul_107 = torch.ops.aten.mul.Tensor(rsqrt_6, primals_59);  primals_59 = None
        unsqueeze_225 = torch.ops.aten.unsqueeze.default(mul_107, 0);  mul_107 = None
        unsqueeze_226 = torch.ops.aten.unsqueeze.default(unsqueeze_225, 2);  unsqueeze_225 = None
        unsqueeze_227 = torch.ops.aten.unsqueeze.default(unsqueeze_226, 3);  unsqueeze_226 = None
        mul_108 = torch.ops.aten.mul.Tensor(where_6, unsqueeze_227);  where_6 = unsqueeze_227 = None
        mul_109 = torch.ops.aten.mul.Tensor(sum_14, rsqrt_6);  sum_14 = rsqrt_6 = None
        add_45 = torch.ops.aten.add.Tensor(slice_6, mul_108);  slice_6 = mul_108 = None
        slice_7 = torch.ops.aten.slice.Tensor(add_45, 1, 0, 16)
        slice_8 = torch.ops.aten.slice.Tensor(add_45, 1, 16, 144);  add_45 = None
        convolution_backward_7 = torch.ops.aten.convolution_backward.default(slice_7, relu_10, primals_56, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_7 = primals_56 = None
        getitem_21 = convolution_backward_7[0]
        getitem_22 = convolution_backward_7[1];  convolution_backward_7 = None
        le_7 = torch.ops.aten.le.Scalar(relu_10, 0);  relu_10 = None
        where_7 = torch.ops.aten.where.self(le_7, full_default, getitem_21);  le_7 = getitem_21 = None
        add_20 = torch.ops.aten.add.Tensor(primals_53, 1e-05);  primals_53 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        unsqueeze_228 = torch.ops.aten.unsqueeze.default(primals_52, 0);  primals_52 = None
        unsqueeze_229 = torch.ops.aten.unsqueeze.default(unsqueeze_228, 2);  unsqueeze_228 = None
        unsqueeze_230 = torch.ops.aten.unsqueeze.default(unsqueeze_229, 3);  unsqueeze_229 = None
        sum_15 = torch.ops.aten.sum.dim_IntList(where_7, [0, 2, 3])
        sub_25 = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_230);  convolution_9 = unsqueeze_230 = None
        mul_110 = torch.ops.aten.mul.Tensor(where_7, sub_25);  sub_25 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(mul_110, [0, 2, 3]);  mul_110 = None
        mul_115 = torch.ops.aten.mul.Tensor(rsqrt_7, primals_54);  primals_54 = None
        unsqueeze_237 = torch.ops.aten.unsqueeze.default(mul_115, 0);  mul_115 = None
        unsqueeze_238 = torch.ops.aten.unsqueeze.default(unsqueeze_237, 2);  unsqueeze_237 = None
        unsqueeze_239 = torch.ops.aten.unsqueeze.default(unsqueeze_238, 3);  unsqueeze_238 = None
        mul_116 = torch.ops.aten.mul.Tensor(where_7, unsqueeze_239);  where_7 = unsqueeze_239 = None
        mul_117 = torch.ops.aten.mul.Tensor(sum_16, rsqrt_7);  sum_16 = rsqrt_7 = None
        convolution_backward_8 = torch.ops.aten.convolution_backward.default(mul_116, relu_9, primals_51, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_116 = primals_51 = None
        getitem_24 = convolution_backward_8[0]
        getitem_25 = convolution_backward_8[1];  convolution_backward_8 = None
        le_8 = torch.ops.aten.le.Scalar(relu_9, 0);  relu_9 = None
        where_8 = torch.ops.aten.where.self(le_8, full_default, getitem_24);  le_8 = getitem_24 = None
        add_18 = torch.ops.aten.add.Tensor(primals_48, 1e-05);  primals_48 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        unsqueeze_240 = torch.ops.aten.unsqueeze.default(primals_47, 0);  primals_47 = None
        unsqueeze_241 = torch.ops.aten.unsqueeze.default(unsqueeze_240, 2);  unsqueeze_240 = None
        unsqueeze_242 = torch.ops.aten.unsqueeze.default(unsqueeze_241, 3);  unsqueeze_241 = None
        sum_17 = torch.ops.aten.sum.dim_IntList(where_8, [0, 2, 3])
        sub_26 = torch.ops.aten.sub.Tensor(cat_3, unsqueeze_242);  cat_3 = unsqueeze_242 = None
        mul_118 = torch.ops.aten.mul.Tensor(where_8, sub_26);  sub_26 = None
        sum_18 = torch.ops.aten.sum.dim_IntList(mul_118, [0, 2, 3]);  mul_118 = None
        mul_123 = torch.ops.aten.mul.Tensor(rsqrt_8, primals_49);  primals_49 = None
        unsqueeze_249 = torch.ops.aten.unsqueeze.default(mul_123, 0);  mul_123 = None
        unsqueeze_250 = torch.ops.aten.unsqueeze.default(unsqueeze_249, 2);  unsqueeze_249 = None
        unsqueeze_251 = torch.ops.aten.unsqueeze.default(unsqueeze_250, 3);  unsqueeze_250 = None
        mul_124 = torch.ops.aten.mul.Tensor(where_8, unsqueeze_251);  where_8 = unsqueeze_251 = None
        mul_125 = torch.ops.aten.mul.Tensor(sum_18, rsqrt_8);  sum_18 = rsqrt_8 = None
        add_48 = torch.ops.aten.add.Tensor(slice_8, mul_124);  slice_8 = mul_124 = None
        slice_9 = torch.ops.aten.slice.Tensor(add_48, 1, 0, 16)
        slice_10 = torch.ops.aten.slice.Tensor(add_48, 1, 16, 128);  add_48 = None
        convolution_backward_9 = torch.ops.aten.convolution_backward.default(slice_9, relu_8, primals_46, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_9 = primals_46 = None
        getitem_27 = convolution_backward_9[0]
        getitem_28 = convolution_backward_9[1];  convolution_backward_9 = None
        le_9 = torch.ops.aten.le.Scalar(relu_8, 0);  relu_8 = None
        where_9 = torch.ops.aten.where.self(le_9, full_default, getitem_27);  le_9 = getitem_27 = None
        add_16 = torch.ops.aten.add.Tensor(primals_43, 1e-05);  primals_43 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        unsqueeze_252 = torch.ops.aten.unsqueeze.default(primals_42, 0);  primals_42 = None
        unsqueeze_253 = torch.ops.aten.unsqueeze.default(unsqueeze_252, 2);  unsqueeze_252 = None
        unsqueeze_254 = torch.ops.aten.unsqueeze.default(unsqueeze_253, 3);  unsqueeze_253 = None
        sum_19 = torch.ops.aten.sum.dim_IntList(where_9, [0, 2, 3])
        sub_27 = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_254);  convolution_7 = unsqueeze_254 = None
        mul_126 = torch.ops.aten.mul.Tensor(where_9, sub_27);  sub_27 = None
        sum_20 = torch.ops.aten.sum.dim_IntList(mul_126, [0, 2, 3]);  mul_126 = None
        mul_131 = torch.ops.aten.mul.Tensor(rsqrt_9, primals_44);  primals_44 = None
        unsqueeze_261 = torch.ops.aten.unsqueeze.default(mul_131, 0);  mul_131 = None
        unsqueeze_262 = torch.ops.aten.unsqueeze.default(unsqueeze_261, 2);  unsqueeze_261 = None
        unsqueeze_263 = torch.ops.aten.unsqueeze.default(unsqueeze_262, 3);  unsqueeze_262 = None
        mul_132 = torch.ops.aten.mul.Tensor(where_9, unsqueeze_263);  where_9 = unsqueeze_263 = None
        mul_133 = torch.ops.aten.mul.Tensor(sum_20, rsqrt_9);  sum_20 = rsqrt_9 = None
        convolution_backward_10 = torch.ops.aten.convolution_backward.default(mul_132, relu_7, primals_41, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_132 = primals_41 = None
        getitem_30 = convolution_backward_10[0]
        getitem_31 = convolution_backward_10[1];  convolution_backward_10 = None
        le_10 = torch.ops.aten.le.Scalar(relu_7, 0);  relu_7 = None
        where_10 = torch.ops.aten.where.self(le_10, full_default, getitem_30);  le_10 = getitem_30 = None
        add_14 = torch.ops.aten.add.Tensor(primals_38, 1e-05);  primals_38 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        unsqueeze_264 = torch.ops.aten.unsqueeze.default(primals_37, 0);  primals_37 = None
        unsqueeze_265 = torch.ops.aten.unsqueeze.default(unsqueeze_264, 2);  unsqueeze_264 = None
        unsqueeze_266 = torch.ops.aten.unsqueeze.default(unsqueeze_265, 3);  unsqueeze_265 = None
        sum_21 = torch.ops.aten.sum.dim_IntList(where_10, [0, 2, 3])
        sub_28 = torch.ops.aten.sub.Tensor(cat_2, unsqueeze_266);  cat_2 = unsqueeze_266 = None
        mul_134 = torch.ops.aten.mul.Tensor(where_10, sub_28);  sub_28 = None
        sum_22 = torch.ops.aten.sum.dim_IntList(mul_134, [0, 2, 3]);  mul_134 = None
        mul_139 = torch.ops.aten.mul.Tensor(rsqrt_10, primals_39);  primals_39 = None
        unsqueeze_273 = torch.ops.aten.unsqueeze.default(mul_139, 0);  mul_139 = None
        unsqueeze_274 = torch.ops.aten.unsqueeze.default(unsqueeze_273, 2);  unsqueeze_273 = None
        unsqueeze_275 = torch.ops.aten.unsqueeze.default(unsqueeze_274, 3);  unsqueeze_274 = None
        mul_140 = torch.ops.aten.mul.Tensor(where_10, unsqueeze_275);  where_10 = unsqueeze_275 = None
        mul_141 = torch.ops.aten.mul.Tensor(sum_22, rsqrt_10);  sum_22 = rsqrt_10 = None
        add_51 = torch.ops.aten.add.Tensor(slice_10, mul_140);  slice_10 = mul_140 = None
        slice_11 = torch.ops.aten.slice.Tensor(add_51, 1, 0, 16)
        slice_12 = torch.ops.aten.slice.Tensor(add_51, 1, 16, 112);  add_51 = None
        convolution_backward_11 = torch.ops.aten.convolution_backward.default(slice_11, relu_6, primals_36, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_11 = primals_36 = None
        getitem_33 = convolution_backward_11[0]
        getitem_34 = convolution_backward_11[1];  convolution_backward_11 = None
        le_11 = torch.ops.aten.le.Scalar(relu_6, 0);  relu_6 = None
        where_11 = torch.ops.aten.where.self(le_11, full_default, getitem_33);  le_11 = getitem_33 = None
        add_12 = torch.ops.aten.add.Tensor(primals_33, 1e-05);  primals_33 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        unsqueeze_276 = torch.ops.aten.unsqueeze.default(primals_32, 0);  primals_32 = None
        unsqueeze_277 = torch.ops.aten.unsqueeze.default(unsqueeze_276, 2);  unsqueeze_276 = None
        unsqueeze_278 = torch.ops.aten.unsqueeze.default(unsqueeze_277, 3);  unsqueeze_277 = None
        sum_23 = torch.ops.aten.sum.dim_IntList(where_11, [0, 2, 3])
        sub_29 = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_278);  convolution_5 = unsqueeze_278 = None
        mul_142 = torch.ops.aten.mul.Tensor(where_11, sub_29);  sub_29 = None
        sum_24 = torch.ops.aten.sum.dim_IntList(mul_142, [0, 2, 3]);  mul_142 = None
        mul_147 = torch.ops.aten.mul.Tensor(rsqrt_11, primals_34);  primals_34 = None
        unsqueeze_285 = torch.ops.aten.unsqueeze.default(mul_147, 0);  mul_147 = None
        unsqueeze_286 = torch.ops.aten.unsqueeze.default(unsqueeze_285, 2);  unsqueeze_285 = None
        unsqueeze_287 = torch.ops.aten.unsqueeze.default(unsqueeze_286, 3);  unsqueeze_286 = None
        mul_148 = torch.ops.aten.mul.Tensor(where_11, unsqueeze_287);  where_11 = unsqueeze_287 = None
        mul_149 = torch.ops.aten.mul.Tensor(sum_24, rsqrt_11);  sum_24 = rsqrt_11 = None
        convolution_backward_12 = torch.ops.aten.convolution_backward.default(mul_148, relu_5, primals_31, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_148 = primals_31 = None
        getitem_36 = convolution_backward_12[0]
        getitem_37 = convolution_backward_12[1];  convolution_backward_12 = None
        le_12 = torch.ops.aten.le.Scalar(relu_5, 0);  relu_5 = None
        where_12 = torch.ops.aten.where.self(le_12, full_default, getitem_36);  le_12 = getitem_36 = None
        add_10 = torch.ops.aten.add.Tensor(primals_28, 1e-05);  primals_28 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        unsqueeze_288 = torch.ops.aten.unsqueeze.default(primals_27, 0);  primals_27 = None
        unsqueeze_289 = torch.ops.aten.unsqueeze.default(unsqueeze_288, 2);  unsqueeze_288 = None
        unsqueeze_290 = torch.ops.aten.unsqueeze.default(unsqueeze_289, 3);  unsqueeze_289 = None
        sum_25 = torch.ops.aten.sum.dim_IntList(where_12, [0, 2, 3])
        sub_30 = torch.ops.aten.sub.Tensor(cat_1, unsqueeze_290);  cat_1 = unsqueeze_290 = None
        mul_150 = torch.ops.aten.mul.Tensor(where_12, sub_30);  sub_30 = None
        sum_26 = torch.ops.aten.sum.dim_IntList(mul_150, [0, 2, 3]);  mul_150 = None
        mul_155 = torch.ops.aten.mul.Tensor(rsqrt_12, primals_29);  primals_29 = None
        unsqueeze_297 = torch.ops.aten.unsqueeze.default(mul_155, 0);  mul_155 = None
        unsqueeze_298 = torch.ops.aten.unsqueeze.default(unsqueeze_297, 2);  unsqueeze_297 = None
        unsqueeze_299 = torch.ops.aten.unsqueeze.default(unsqueeze_298, 3);  unsqueeze_298 = None
        mul_156 = torch.ops.aten.mul.Tensor(where_12, unsqueeze_299);  where_12 = unsqueeze_299 = None
        mul_157 = torch.ops.aten.mul.Tensor(sum_26, rsqrt_12);  sum_26 = rsqrt_12 = None
        add_54 = torch.ops.aten.add.Tensor(slice_12, mul_156);  slice_12 = mul_156 = None
        slice_13 = torch.ops.aten.slice.Tensor(add_54, 1, 0, 16)
        slice_14 = torch.ops.aten.slice.Tensor(add_54, 1, 16, 96);  add_54 = None
        convolution_backward_13 = torch.ops.aten.convolution_backward.default(slice_13, relu_4, primals_26, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_13 = primals_26 = None
        getitem_39 = convolution_backward_13[0]
        getitem_40 = convolution_backward_13[1];  convolution_backward_13 = None
        le_13 = torch.ops.aten.le.Scalar(relu_4, 0);  relu_4 = None
        where_13 = torch.ops.aten.where.self(le_13, full_default, getitem_39);  le_13 = getitem_39 = None
        add_8 = torch.ops.aten.add.Tensor(primals_23, 1e-05);  primals_23 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        unsqueeze_300 = torch.ops.aten.unsqueeze.default(primals_22, 0);  primals_22 = None
        unsqueeze_301 = torch.ops.aten.unsqueeze.default(unsqueeze_300, 2);  unsqueeze_300 = None
        unsqueeze_302 = torch.ops.aten.unsqueeze.default(unsqueeze_301, 3);  unsqueeze_301 = None
        sum_27 = torch.ops.aten.sum.dim_IntList(where_13, [0, 2, 3])
        sub_31 = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_302);  convolution_3 = unsqueeze_302 = None
        mul_158 = torch.ops.aten.mul.Tensor(where_13, sub_31);  sub_31 = None
        sum_28 = torch.ops.aten.sum.dim_IntList(mul_158, [0, 2, 3]);  mul_158 = None
        mul_163 = torch.ops.aten.mul.Tensor(rsqrt_13, primals_24);  primals_24 = None
        unsqueeze_309 = torch.ops.aten.unsqueeze.default(mul_163, 0);  mul_163 = None
        unsqueeze_310 = torch.ops.aten.unsqueeze.default(unsqueeze_309, 2);  unsqueeze_309 = None
        unsqueeze_311 = torch.ops.aten.unsqueeze.default(unsqueeze_310, 3);  unsqueeze_310 = None
        mul_164 = torch.ops.aten.mul.Tensor(where_13, unsqueeze_311);  where_13 = unsqueeze_311 = None
        mul_165 = torch.ops.aten.mul.Tensor(sum_28, rsqrt_13);  sum_28 = rsqrt_13 = None
        convolution_backward_14 = torch.ops.aten.convolution_backward.default(mul_164, relu_3, primals_21, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_164 = primals_21 = None
        getitem_42 = convolution_backward_14[0]
        getitem_43 = convolution_backward_14[1];  convolution_backward_14 = None
        le_14 = torch.ops.aten.le.Scalar(relu_3, 0);  relu_3 = None
        where_14 = torch.ops.aten.where.self(le_14, full_default, getitem_42);  le_14 = getitem_42 = None
        add_6 = torch.ops.aten.add.Tensor(primals_18, 1e-05);  primals_18 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        unsqueeze_312 = torch.ops.aten.unsqueeze.default(primals_17, 0);  primals_17 = None
        unsqueeze_313 = torch.ops.aten.unsqueeze.default(unsqueeze_312, 2);  unsqueeze_312 = None
        unsqueeze_314 = torch.ops.aten.unsqueeze.default(unsqueeze_313, 3);  unsqueeze_313 = None
        sum_29 = torch.ops.aten.sum.dim_IntList(where_14, [0, 2, 3])
        sub_32 = torch.ops.aten.sub.Tensor(avg_pool2d, unsqueeze_314);  avg_pool2d = unsqueeze_314 = None
        mul_166 = torch.ops.aten.mul.Tensor(where_14, sub_32);  sub_32 = None
        sum_30 = torch.ops.aten.sum.dim_IntList(mul_166, [0, 2, 3]);  mul_166 = None
        mul_171 = torch.ops.aten.mul.Tensor(rsqrt_14, primals_19);  primals_19 = None
        unsqueeze_321 = torch.ops.aten.unsqueeze.default(mul_171, 0);  mul_171 = None
        unsqueeze_322 = torch.ops.aten.unsqueeze.default(unsqueeze_321, 2);  unsqueeze_321 = None
        unsqueeze_323 = torch.ops.aten.unsqueeze.default(unsqueeze_322, 3);  unsqueeze_322 = None
        mul_172 = torch.ops.aten.mul.Tensor(where_14, unsqueeze_323);  where_14 = unsqueeze_323 = None
        mul_173 = torch.ops.aten.mul.Tensor(sum_30, rsqrt_14);  sum_30 = rsqrt_14 = None
        add_57 = torch.ops.aten.add.Tensor(slice_14, mul_172);  slice_14 = mul_172 = None
        avg_pool2d_backward_1 = torch.ops.aten.avg_pool2d_backward.default(add_57, convolution_2, [2, 2], [2, 2], [0, 0], False, True, None);  add_57 = convolution_2 = None
        convolution_backward_15 = torch.ops.aten.convolution_backward.default(avg_pool2d_backward_1, relu_2, primals_16, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  avg_pool2d_backward_1 = primals_16 = None
        getitem_45 = convolution_backward_15[0]
        getitem_46 = convolution_backward_15[1];  convolution_backward_15 = None
        le_15 = torch.ops.aten.le.Scalar(relu_2, 0);  relu_2 = None
        where_15 = torch.ops.aten.where.self(le_15, full_default, getitem_45);  le_15 = getitem_45 = None
        add_4 = torch.ops.aten.add.Tensor(primals_13, 1e-05);  primals_13 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        unsqueeze_324 = torch.ops.aten.unsqueeze.default(primals_12, 0);  primals_12 = None
        unsqueeze_325 = torch.ops.aten.unsqueeze.default(unsqueeze_324, 2);  unsqueeze_324 = None
        unsqueeze_326 = torch.ops.aten.unsqueeze.default(unsqueeze_325, 3);  unsqueeze_325 = None
        sum_31 = torch.ops.aten.sum.dim_IntList(where_15, [0, 2, 3])
        sub_33 = torch.ops.aten.sub.Tensor(cat, unsqueeze_326);  cat = unsqueeze_326 = None
        mul_174 = torch.ops.aten.mul.Tensor(where_15, sub_33);  sub_33 = None
        sum_32 = torch.ops.aten.sum.dim_IntList(mul_174, [0, 2, 3]);  mul_174 = None
        mul_179 = torch.ops.aten.mul.Tensor(rsqrt_15, primals_14);  primals_14 = None
        unsqueeze_333 = torch.ops.aten.unsqueeze.default(mul_179, 0);  mul_179 = None
        unsqueeze_334 = torch.ops.aten.unsqueeze.default(unsqueeze_333, 2);  unsqueeze_333 = None
        unsqueeze_335 = torch.ops.aten.unsqueeze.default(unsqueeze_334, 3);  unsqueeze_334 = None
        mul_180 = torch.ops.aten.mul.Tensor(where_15, unsqueeze_335);  where_15 = unsqueeze_335 = None
        mul_181 = torch.ops.aten.mul.Tensor(sum_32, rsqrt_15);  sum_32 = rsqrt_15 = None
        slice_15 = torch.ops.aten.slice.Tensor(mul_180, 1, 0, 16)
        slice_16 = torch.ops.aten.slice.Tensor(mul_180, 1, 16, 160);  mul_180 = None
        convolution_backward_16 = torch.ops.aten.convolution_backward.default(slice_15, relu_1, primals_11, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]);  slice_15 = primals_11 = None
        getitem_48 = convolution_backward_16[0]
        getitem_49 = convolution_backward_16[1];  convolution_backward_16 = None
        le_16 = torch.ops.aten.le.Scalar(relu_1, 0);  relu_1 = None
        where_16 = torch.ops.aten.where.self(le_16, full_default, getitem_48);  le_16 = getitem_48 = None
        add_2 = torch.ops.aten.add.Tensor(primals_8, 1e-05);  primals_8 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        unsqueeze_336 = torch.ops.aten.unsqueeze.default(primals_7, 0);  primals_7 = None
        unsqueeze_337 = torch.ops.aten.unsqueeze.default(unsqueeze_336, 2);  unsqueeze_336 = None
        unsqueeze_338 = torch.ops.aten.unsqueeze.default(unsqueeze_337, 3);  unsqueeze_337 = None
        sum_33 = torch.ops.aten.sum.dim_IntList(where_16, [0, 2, 3])
        sub_34 = torch.ops.aten.sub.Tensor(convolution, unsqueeze_338);  convolution = unsqueeze_338 = None
        mul_182 = torch.ops.aten.mul.Tensor(where_16, sub_34);  sub_34 = None
        sum_34 = torch.ops.aten.sum.dim_IntList(mul_182, [0, 2, 3]);  mul_182 = None
        mul_187 = torch.ops.aten.mul.Tensor(rsqrt_16, primals_9);  primals_9 = None
        unsqueeze_345 = torch.ops.aten.unsqueeze.default(mul_187, 0);  mul_187 = None
        unsqueeze_346 = torch.ops.aten.unsqueeze.default(unsqueeze_345, 2);  unsqueeze_345 = None
        unsqueeze_347 = torch.ops.aten.unsqueeze.default(unsqueeze_346, 3);  unsqueeze_346 = None
        mul_188 = torch.ops.aten.mul.Tensor(where_16, unsqueeze_347);  where_16 = unsqueeze_347 = None
        mul_189 = torch.ops.aten.mul.Tensor(sum_34, rsqrt_16);  sum_34 = rsqrt_16 = None
        convolution_backward_17 = torch.ops.aten.convolution_backward.default(mul_188, relu, primals_6, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_188 = primals_6 = None
        getitem_51 = convolution_backward_17[0]
        getitem_52 = convolution_backward_17[1];  convolution_backward_17 = None
        le_17 = torch.ops.aten.le.Scalar(relu, 0);  relu = None
        where_17 = torch.ops.aten.where.self(le_17, full_default, getitem_51);  le_17 = full_default = getitem_51 = None
        add = torch.ops.aten.add.Tensor(primals_3, 1e-05);  primals_3 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze_348 = torch.ops.aten.unsqueeze.default(primals_2, 0);  primals_2 = None
        unsqueeze_349 = torch.ops.aten.unsqueeze.default(unsqueeze_348, 2);  unsqueeze_348 = None
        unsqueeze_350 = torch.ops.aten.unsqueeze.default(unsqueeze_349, 3);  unsqueeze_349 = None
        sum_35 = torch.ops.aten.sum.dim_IntList(where_17, [0, 2, 3])
        sub_35 = torch.ops.aten.sub.Tensor(primals_1, unsqueeze_350);  primals_1 = unsqueeze_350 = None
        mul_190 = torch.ops.aten.mul.Tensor(where_17, sub_35);  sub_35 = None
        sum_36 = torch.ops.aten.sum.dim_IntList(mul_190, [0, 2, 3]);  mul_190 = None
        mul_195 = torch.ops.aten.mul.Tensor(rsqrt_17, primals_4);  primals_4 = None
        unsqueeze_357 = torch.ops.aten.unsqueeze.default(mul_195, 0);  mul_195 = None
        unsqueeze_358 = torch.ops.aten.unsqueeze.default(unsqueeze_357, 2);  unsqueeze_357 = None
        unsqueeze_359 = torch.ops.aten.unsqueeze.default(unsqueeze_358, 3);  unsqueeze_358 = None
        mul_196 = torch.ops.aten.mul.Tensor(where_17, unsqueeze_359);  where_17 = unsqueeze_359 = None
        mul_197 = torch.ops.aten.mul.Tensor(sum_36, rsqrt_17);  sum_36 = rsqrt_17 = None
        add_61 = torch.ops.aten.add.Tensor(slice_16, mul_196);  slice_16 = mul_196 = None
        return (add_61, None, None, mul_197, sum_35, getitem_52, None, None, mul_189, sum_33, getitem_49, None, None, mul_181, sum_31, getitem_46, None, None, mul_173, sum_29, getitem_43, None, None, mul_165, sum_27, getitem_40, None, None, mul_157, sum_25, getitem_37, None, None, mul_149, sum_23, getitem_34, None, None, mul_141, sum_21, getitem_31, None, None, mul_133, sum_19, getitem_28, None, None, mul_125, sum_17, getitem_25, None, None, mul_117, sum_15, getitem_22, None, None, mul_109, sum_13, getitem_19, None, None, mul_101, sum_11, getitem_16, None, None, mul_93, sum_9, getitem_13, None, None, mul_85, sum_7, getitem_10, None, None, mul_77, sum_5, getitem_7, None, None, mul_69, sum_3, getitem_4, None, None, mul_61, sum_1, getitem_1)

def load_args(reader):
    buf0 = reader.storage(None, 18874368, device=device(type='npu', index=0))
    reader.tensor(buf0, (128, 144, 16, 16), is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 576, device=device(type='npu', index=0))
    reader.tensor(buf1, (144,), is_leaf=True)  # primals_2
    buf2 = reader.storage(None, 576, device=device(type='npu', index=0))
    reader.tensor(buf2, (144,), is_leaf=True)  # primals_3
    buf3 = reader.storage(None, 576, device=device(type='npu', index=0))
    reader.tensor(buf3, (144,), is_leaf=True)  # primals_4
    buf4 = reader.storage(None, 18432, device=device(type='npu', index=0))
    reader.tensor(buf4, (32, 144, 1, 1), is_leaf=True)  # primals_6
    buf5 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf5, (32,), is_leaf=True)  # primals_7
    buf6 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf6, (32,), is_leaf=True)  # primals_8
    buf7 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf7, (32,), is_leaf=True)  # primals_9
    buf8 = reader.storage(None, 18432, device=device(type='npu', index=0))
    reader.tensor(buf8, (16, 32, 3, 3), is_leaf=True)  # primals_11
    buf9 = reader.storage(None, 640, device=device(type='npu', index=0))
    reader.tensor(buf9, (160,), is_leaf=True)  # primals_12
    buf10 = reader.storage(None, 640, device=device(type='npu', index=0))
    reader.tensor(buf10, (160,), is_leaf=True)  # primals_13
    buf11 = reader.storage(None, 640, device=device(type='npu', index=0))
    reader.tensor(buf11, (160,), is_leaf=True)  # primals_14
    buf12 = reader.storage(None, 51200, device=device(type='npu', index=0))
    reader.tensor(buf12, (80, 160, 1, 1), is_leaf=True)  # primals_16
    buf13 = reader.storage(None, 320, device=device(type='npu', index=0))
    reader.tensor(buf13, (80,), is_leaf=True)  # primals_17
    buf14 = reader.storage(None, 320, device=device(type='npu', index=0))
    reader.tensor(buf14, (80,), is_leaf=True)  # primals_18
    buf15 = reader.storage(None, 320, device=device(type='npu', index=0))
    reader.tensor(buf15, (80,), is_leaf=True)  # primals_19
    buf16 = reader.storage(None, 10240, device=device(type='npu', index=0))
    reader.tensor(buf16, (32, 80, 1, 1), is_leaf=True)  # primals_21
    buf17 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf17, (32,), is_leaf=True)  # primals_22
    buf18 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf18, (32,), is_leaf=True)  # primals_23
    buf19 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf19, (32,), is_leaf=True)  # primals_24
    buf20 = reader.storage(None, 18432, device=device(type='npu', index=0))
    reader.tensor(buf20, (16, 32, 3, 3), is_leaf=True)  # primals_26
    buf21 = reader.storage(None, 384, device=device(type='npu', index=0))
    reader.tensor(buf21, (96,), is_leaf=True)  # primals_27
    buf22 = reader.storage(None, 384, device=device(type='npu', index=0))
    reader.tensor(buf22, (96,), is_leaf=True)  # primals_28
    buf23 = reader.storage(None, 384, device=device(type='npu', index=0))
    reader.tensor(buf23, (96,), is_leaf=True)  # primals_29
    buf24 = reader.storage(None, 12288, device=device(type='npu', index=0))
    reader.tensor(buf24, (32, 96, 1, 1), is_leaf=True)  # primals_31
    buf25 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf25, (32,), is_leaf=True)  # primals_32
    buf26 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf26, (32,), is_leaf=True)  # primals_33
    buf27 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf27, (32,), is_leaf=True)  # primals_34
    buf28 = reader.storage(None, 18432, device=device(type='npu', index=0))
    reader.tensor(buf28, (16, 32, 3, 3), is_leaf=True)  # primals_36
    buf29 = reader.storage(None, 448, device=device(type='npu', index=0))
    reader.tensor(buf29, (112,), is_leaf=True)  # primals_37
    buf30 = reader.storage(None, 448, device=device(type='npu', index=0))
    reader.tensor(buf30, (112,), is_leaf=True)  # primals_38
    buf31 = reader.storage(None, 448, device=device(type='npu', index=0))
    reader.tensor(buf31, (112,), is_leaf=True)  # primals_39
    buf32 = reader.storage(None, 14336, device=device(type='npu', index=0))
    reader.tensor(buf32, (32, 112, 1, 1), is_leaf=True)  # primals_41
    buf33 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf33, (32,), is_leaf=True)  # primals_42
    buf34 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf34, (32,), is_leaf=True)  # primals_43
    buf35 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf35, (32,), is_leaf=True)  # primals_44
    buf36 = reader.storage(None, 18432, device=device(type='npu', index=0))
    reader.tensor(buf36, (16, 32, 3, 3), is_leaf=True)  # primals_46
    buf37 = reader.storage(None, 512, device=device(type='npu', index=0))
    reader.tensor(buf37, (128,), is_leaf=True)  # primals_47
    buf38 = reader.storage(None, 512, device=device(type='npu', index=0))
    reader.tensor(buf38, (128,), is_leaf=True)  # primals_48
    buf39 = reader.storage(None, 512, device=device(type='npu', index=0))
    reader.tensor(buf39, (128,), is_leaf=True)  # primals_49
    buf40 = reader.storage(None, 16384, device=device(type='npu', index=0))
    reader.tensor(buf40, (32, 128, 1, 1), is_leaf=True)  # primals_51
    buf41 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf41, (32,), is_leaf=True)  # primals_52
    buf42 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf42, (32,), is_leaf=True)  # primals_53
    buf43 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf43, (32,), is_leaf=True)  # primals_54
    buf44 = reader.storage(None, 18432, device=device(type='npu', index=0))
    reader.tensor(buf44, (16, 32, 3, 3), is_leaf=True)  # primals_56
    buf45 = reader.storage(None, 576, device=device(type='npu', index=0))
    reader.tensor(buf45, (144,), is_leaf=True)  # primals_57
    buf46 = reader.storage(None, 576, device=device(type='npu', index=0))
    reader.tensor(buf46, (144,), is_leaf=True)  # primals_58
    buf47 = reader.storage(None, 576, device=device(type='npu', index=0))
    reader.tensor(buf47, (144,), is_leaf=True)  # primals_59
    buf48 = reader.storage(None, 18432, device=device(type='npu', index=0))
    reader.tensor(buf48, (32, 144, 1, 1), is_leaf=True)  # primals_61
    buf49 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf49, (32,), is_leaf=True)  # primals_62
    buf50 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf50, (32,), is_leaf=True)  # primals_63
    buf51 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf51, (32,), is_leaf=True)  # primals_64
    buf52 = reader.storage(None, 18432, device=device(type='npu', index=0))
    reader.tensor(buf52, (16, 32, 3, 3), is_leaf=True)  # primals_66
    buf53 = reader.storage(None, 640, device=device(type='npu', index=0))
    reader.tensor(buf53, (160,), is_leaf=True)  # primals_67
    buf54 = reader.storage(None, 640, device=device(type='npu', index=0))
    reader.tensor(buf54, (160,), is_leaf=True)  # primals_68
    buf55 = reader.storage(None, 640, device=device(type='npu', index=0))
    reader.tensor(buf55, (160,), is_leaf=True)  # primals_69
    buf56 = reader.storage(None, 20480, device=device(type='npu', index=0))
    reader.tensor(buf56, (32, 160, 1, 1), is_leaf=True)  # primals_71
    buf57 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf57, (32,), is_leaf=True)  # primals_72
    buf58 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf58, (32,), is_leaf=True)  # primals_73
    buf59 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf59, (32,), is_leaf=True)  # primals_74
    buf60 = reader.storage(None, 18432, device=device(type='npu', index=0))
    reader.tensor(buf60, (16, 32, 3, 3), is_leaf=True)  # primals_76
    buf61 = reader.storage(None, 704, device=device(type='npu', index=0))
    reader.tensor(buf61, (176,), is_leaf=True)  # primals_77
    buf62 = reader.storage(None, 704, device=device(type='npu', index=0))
    reader.tensor(buf62, (176,), is_leaf=True)  # primals_78
    buf63 = reader.storage(None, 704, device=device(type='npu', index=0))
    reader.tensor(buf63, (176,), is_leaf=True)  # primals_79
    buf64 = reader.storage(None, 61952, device=device(type='npu', index=0))
    reader.tensor(buf64, (88, 176, 1, 1), is_leaf=True)  # primals_81
    buf65 = reader.storage(None, 352, device=device(type='npu', index=0))
    reader.tensor(buf65, (88,), is_leaf=True)  # primals_82
    buf66 = reader.storage(None, 352, device=device(type='npu', index=0))
    reader.tensor(buf66, (88,), is_leaf=True)  # primals_83
    buf67 = reader.storage(None, 352, device=device(type='npu', index=0))
    reader.tensor(buf67, (88,), is_leaf=True)  # primals_84
    buf68 = reader.storage(None, 11264, device=device(type='npu', index=0))
    reader.tensor(buf68, (32, 88, 1, 1), is_leaf=True)  # primals_86
    buf69 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf69, (32,), is_leaf=True)  # primals_87
    buf70 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf70, (32,), is_leaf=True)  # primals_88
    buf71 = reader.storage(None, 128, device=device(type='npu', index=0))
    reader.tensor(buf71, (32,), is_leaf=True)  # primals_89
    buf72 = reader.storage(None, 18432, device=device(type='npu', index=0))
    reader.tensor(buf72, (16, 32, 3, 3), is_leaf=True)  # primals_91
    buf73 = reader.storage(None, 18874368, device=device(type='npu', index=0))
    reader.tensor(buf73, (128, 144, 16, 16), is_leaf=True)  # relu
    buf74 = reader.storage(None, 4194304, device=device(type='npu', index=0))
    reader.tensor(buf74, (128, 32, 16, 16), is_leaf=True)  # convolution
    buf75 = reader.storage(None, 4194304, device=device(type='npu', index=0))
    reader.tensor(buf75, (128, 32, 16, 16), is_leaf=True)  # relu_1
    buf76 = reader.storage(None, 20971520, device=device(type='npu', index=0))
    reader.tensor(buf76, (128, 160, 16, 16), is_leaf=True)  # cat
    buf77 = reader.storage(None, 20971520, device=device(type='npu', index=0))
    reader.tensor(buf77, (128, 160, 16, 16), is_leaf=True)  # relu_2
    buf78 = reader.storage(None, 10485760, device=device(type='npu', index=0))
    reader.tensor(buf78, (128, 80, 16, 16), is_leaf=True)  # convolution_2
    buf79 = reader.storage(None, 2621440, device=device(type='npu', index=0))
    reader.tensor(buf79, (128, 80, 8, 8), is_leaf=True)  # avg_pool2d
    buf80 = reader.storage(None, 2621440, device=device(type='npu', index=0))
    reader.tensor(buf80, (128, 80, 8, 8), is_leaf=True)  # relu_3
    buf81 = reader.storage(None, 1048576, device=device(type='npu', index=0))
    reader.tensor(buf81, (128, 32, 8, 8), is_leaf=True)  # convolution_3
    buf82 = reader.storage(None, 1048576, device=device(type='npu', index=0))
    reader.tensor(buf82, (128, 32, 8, 8), is_leaf=True)  # relu_4
    buf83 = reader.storage(None, 3145728, device=device(type='npu', index=0))
    reader.tensor(buf83, (128, 96, 8, 8), is_leaf=True)  # cat_1
    buf84 = reader.storage(None, 3145728, device=device(type='npu', index=0))
    reader.tensor(buf84, (128, 96, 8, 8), is_leaf=True)  # relu_5
    buf85 = reader.storage(None, 1048576, device=device(type='npu', index=0))
    reader.tensor(buf85, (128, 32, 8, 8), is_leaf=True)  # convolution_5
    buf86 = reader.storage(None, 1048576, device=device(type='npu', index=0))
    reader.tensor(buf86, (128, 32, 8, 8), is_leaf=True)  # relu_6
    buf87 = reader.storage(None, 3670016, device=device(type='npu', index=0))
    reader.tensor(buf87, (128, 112, 8, 8), is_leaf=True)  # cat_2
    buf88 = reader.storage(None, 3670016, device=device(type='npu', index=0))
    reader.tensor(buf88, (128, 112, 8, 8), is_leaf=True)  # relu_7
    buf89 = reader.storage(None, 1048576, device=device(type='npu', index=0))
    reader.tensor(buf89, (128, 32, 8, 8), is_leaf=True)  # convolution_7
    buf90 = reader.storage(None, 1048576, device=device(type='npu', index=0))
    reader.tensor(buf90, (128, 32, 8, 8), is_leaf=True)  # relu_8
    buf91 = reader.storage(None, 4194304, device=device(type='npu', index=0))
    reader.tensor(buf91, (128, 128, 8, 8), is_leaf=True)  # cat_3
    buf92 = reader.storage(None, 4194304, device=device(type='npu', index=0))
    reader.tensor(buf92, (128, 128, 8, 8), is_leaf=True)  # relu_9
    buf93 = reader.storage(None, 1048576, device=device(type='npu', index=0))
    reader.tensor(buf93, (128, 32, 8, 8), is_leaf=True)  # convolution_9
    buf94 = reader.storage(None, 1048576, device=device(type='npu', index=0))
    reader.tensor(buf94, (128, 32, 8, 8), is_leaf=True)  # relu_10
    buf95 = reader.storage(None, 4718592, device=device(type='npu', index=0))
    reader.tensor(buf95, (128, 144, 8, 8), is_leaf=True)  # cat_4
    buf96 = reader.storage(None, 4718592, device=device(type='npu', index=0))
    reader.tensor(buf96, (128, 144, 8, 8), is_leaf=True)  # relu_11
    buf97 = reader.storage(None, 1048576, device=device(type='npu', index=0))
    reader.tensor(buf97, (128, 32, 8, 8), is_leaf=True)  # convolution_11
    buf98 = reader.storage(None, 1048576, device=device(type='npu', index=0))
    reader.tensor(buf98, (128, 32, 8, 8), is_leaf=True)  # relu_12
    buf99 = reader.storage(None, 5242880, device=device(type='npu', index=0))
    reader.tensor(buf99, (128, 160, 8, 8), is_leaf=True)  # cat_5
    buf100 = reader.storage(None, 5242880, device=device(type='npu', index=0))
    reader.tensor(buf100, (128, 160, 8, 8), is_leaf=True)  # relu_13
    buf101 = reader.storage(None, 1048576, device=device(type='npu', index=0))
    reader.tensor(buf101, (128, 32, 8, 8), is_leaf=True)  # convolution_13
    buf102 = reader.storage(None, 1048576, device=device(type='npu', index=0))
    reader.tensor(buf102, (128, 32, 8, 8), is_leaf=True)  # relu_14
    buf103 = reader.storage(None, 5767168, device=device(type='npu', index=0))
    reader.tensor(buf103, (128, 176, 8, 8), is_leaf=True)  # cat_6
    buf104 = reader.storage(None, 5767168, device=device(type='npu', index=0))
    reader.tensor(buf104, (128, 176, 8, 8), is_leaf=True)  # relu_15
    buf105 = reader.storage(None, 2883584, device=device(type='npu', index=0))
    reader.tensor(buf105, (128, 88, 8, 8), is_leaf=True)  # convolution_15
    buf106 = reader.storage(None, 720896, device=device(type='npu', index=0))
    reader.tensor(buf106, (128, 88, 4, 4), is_leaf=True)  # avg_pool2d_1
    buf107 = reader.storage(None, 720896, device=device(type='npu', index=0))
    reader.tensor(buf107, (128, 88, 4, 4), is_leaf=True)  # relu_16
    buf108 = reader.storage(None, 262144, device=device(type='npu', index=0))
    reader.tensor(buf108, (128, 32, 4, 4), is_leaf=True)  # convolution_16
    buf109 = reader.storage(None, 262144, device=device(type='npu', index=0))
    reader.tensor(buf109, (128, 32, 4, 4), is_leaf=True)  # relu_17
    buf110 = reader.storage(None, 851968, device=device(type='npu', index=0))
    reader.tensor(buf110, (128, 104, 4, 4), is_leaf=True)  # tangents_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)