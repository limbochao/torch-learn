"""Process-local compiler probes for fixed Electra and GraphSAGE TorchBench inputs."""
import inspect
import os
import runpy
import sys

import torch
from torch._inductor.graph import GraphLowering
from torch._inductor import lowering
from torch._inductor.decomposition import select_decomp_table


def source(fn):
    if fn is None:
        return 'none'
    f = inspect.unwrap(fn)
    return str(getattr(f, '__module__', '?')) + '.' + str(getattr(f, '__qualname__', '?'))


def retain_index_input():
    original = GraphLowering.call_function

    def call(self, target, args, kwargs):
        if target == torch.ops.aten.index.Tensor:
            x, indices = args
            if tuple(x.get_size()) == (100000, 64) and len(indices) == 1:
                assert tuple(indices[0].get_size()) == (2000000,)
                print('INDEX_PROBE', self.current_node.name,
                      source(select_decomp_table().get(torch.ops.aten.index_select.default)),
                      source(lowering.lowerings.get(target)), type(x.data.data).__name__, flush=True)
                x.realize()
                print('INDEX_SOURCE', self.current_node.name, x.get_name(), flush=True)
        return original(self, target, args, kwargs)

    GraphLowering.call_function = call


def vectorize_random():
    import re
    from torch._inductor.codegen.triton import TritonKernel

    original = TritonKernel.codegen_kernel

    def codegen(self, *args, **kwargs):
        s = original(self, *args, **kwargs)
        if 'tl.rand(' not in s or 'xindex = xoffset + tl.arange(0, XBLOCK)[:, None]' not in s:
            return s
        shape = re.search(r'xnumel = (\d+)\n +r0_numel = (\d+)\n +R0_BLOCK: tl.constexpr = (\d+)', s)
        if shape is None:
            return s
        height, width, block = map(int, shape.groups())
        if (height, width) not in [(65536, 512), (16384, 256)] or width != block:
            return s
        pattern = (r'^( +)(tmp\d+) = tl.rand\((tmp\d+), \((tmp\d+)\).to\(tl.uint32\)\)$')
        m = re.search(pattern, s, re.M)
        assert m is not None and s.count('tl.rand(') == 1
        pad, out, seed, offset = m.groups()
        assert f'{offset} = (r0_1 + {width}*x0).to(tl.int32)' in s and 'x0 = xindex' in s
        lines = [
            'q = xindex * (R0_BLOCK // 4) + tl.arange(0, R0_BLOCK // 4)[None, :]',
            f'rnd0, rnd1, rnd2, rnd3 = tl.rand4x({seed}, q.to(tl.uint32))',
            'lanes = tl.join(tl.join(rnd0, rnd2), tl.join(rnd1, rnd3))',
            f'{out} = tl.reshape(lanes, [XBLOCK, R0_BLOCK])',
        ]
        print('RNG_PROBE', height, width, source(select_decomp_table().get(torch.ops.aten.native_dropout.default)),
              flush=True)
        return s[:m.start()] + '\n'.join(pad + line for line in lines) + s[m.end():]

    TritonKernel.codegen_kernel = codegen


def retain_index_select():
    from torch._inductor.decomposition import decompositions, fast_random_decomps
    from torch._inductor.ir import Pointwise

    target_op = torch.ops.aten.index_select.default
    decompositions.pop(target_op)
    fast_random_decomps.cache_clear()
    original = GraphLowering.call_function

    def call(self, target, args, kwargs):
        if target == target_op:
            x, dim, idx = args
            assert dim in (0, -2) and tuple(x.get_size()) == (100000, 64)
            assert tuple(idx.get_size()) == (2000000,) and idx.get_dtype() == torch.int64
            x.realize()
            print('SELECT_PROBE', self.current_node.name, x.get_name(), flush=True)
            size, fn, _ = lowering.index_impl_helper(x, [idx], check=True, wrap_neg=False)
            return Pointwise.create(device=x.get_device(), dtype=x.get_dtype(), inner_fn=fn, ranges=size)
        return original(self, target, args, kwargs)

    GraphLowering.call_function = call


def main():
    entry, *args = sys.argv[1:]
    sys.argv = [entry, *args]
    model = args[args.index('--only') + 1]
    assert not os.environ.get('NPU_INDUCTOR_FALLBACK_LIST')
    mode = os.environ['PERF_TEST_CHANGE']
    if mode == 'rand4x':
        assert model == 'ElectraForCausalLM'
        vectorize_random()
    elif mode == 'select_rows':
        assert model == 'basic_gnn_sage'
        retain_index_select()
    elif mode == 'reuse':
        assert model == 'basic_gnn_sage'
        retain_index_input()
    else:
        raise ValueError(mode)
    runpy.run_path(entry, run_name='__main__')


if __name__ == '__main__':
    main()
