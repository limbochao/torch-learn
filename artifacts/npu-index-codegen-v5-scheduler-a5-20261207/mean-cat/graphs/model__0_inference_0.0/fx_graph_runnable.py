
import os
os.environ['TRITON_STORE_BINARY_ONLY'] = '0'
os.environ['TORCH_COMPILE_DEBUG'] = '1'
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/mean-cat/inductor-cache/tmpci7e3rwn'
os.environ['TRITON_CACHE_DIR'] = '/home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/mean-cat/inductor-cache/tmpci7e3rwn/triton'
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
torch._dynamo.config.assume_static_by_default = True
torch._dynamo.config.automatic_dynamic_shapes = False
torch._inductor.config.cpp_wrapper = False
torch._inductor.config.post_grad_fusion_options = {'fav3_partition': {}}
torch._inductor.config.max_autotune = True
torch._inductor.config.loop_reindexing_after_fusion = False
torch._inductor.config.combo_kernels = True
torch._inductor.config.combo_kernel_per_subkernel_blocks = True
torch._inductor.config.aten_distributed_optimizations.collective_estimator = 'benchmark'
torch._inductor.config.aten_distributed_optimizations.compute_estimator = 'benchmark'
torch._inductor.config.aten_distributed_optimizations.enable_fusion_regions = False
torch._inductor.config.aten_distributed_optimizations.pre_bucketing_fsdp_collectives = False
torch._inductor.config.compile_threads = 1
torch._inductor.config.comprehensive_padding = False
torch._inductor.config.cpp.march = ''
torch._inductor.config.triton.coalesce_tiling_analysis = False
torch._inductor.config.triton.mix_order_reduction = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.enabled = False
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.debug_partitioner = True
torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access = True
torch._functorch.config.unlift_effect_tokens = True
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



    def forward(self, arg0_1, arg1_1, arg2_1):
        mean = torch.ops.aten.mean.dim(arg0_1, [2]);  arg0_1 = None
        view = torch.ops.aten.view.default(mean, [199, 640]);  mean = None
        mean_1 = torch.ops.aten.mean.dim(arg1_1, [2]);  arg1_1 = None
        view_1 = torch.ops.aten.view.default(mean_1, [199, 640]);  mean_1 = None
        cat = torch.ops.aten.cat.default([arg2_1, view, view_1, arg2_1, arg2_1], 1);  arg2_1 = None
        return (view, view_1, cat)

def load_args(reader):
    buf0 = reader.storage(None, 1528320, device=device(type='npu', index=0), dtype_hint=torch.float16)
    reader.tensor(buf0, (199, 10, 6, 64), dtype=torch.float16, is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 2547200, device=device(type='npu', index=0), dtype_hint=torch.float16)
    reader.tensor(buf1, (199, 10, 10, 64), dtype=torch.float16, is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 254720, device=device(type='npu', index=0), dtype_hint=torch.float16)
    reader.tensor(buf2, (199, 640), dtype=torch.float16, is_leaf=True)  # arg2_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)