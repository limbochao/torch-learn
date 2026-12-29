"""Run one reversible, process-local diagnostic without modifying the CI models or installed code."""
import os
import runpy
import sys

def run():
    entry, *args = sys.argv[1:]
    sys.argv = [entry, *args]
    model = args[args.index('--only') + 1]
    change = os.environ['PERF_TEST_CHANGE']
    print(f'Diagnostic {change} for {model}', flush=True)
    import torch
    from torch._inductor.decomposition import decompositions, fast_random_decomps
    if change == 'index_select':
        assert model == 'basic_gnn_sage'
        op = torch.ops.aten.index_select.default
        removed = decompositions.pop(op)
        print('Removed decomposition for', op, removed, flush=True)
        fast_random_decomps.cache_clear()
    elif change in ('dropout', 'lossgrad'):
        assert model == 'ElectraForCausalLM'
        from torch_npu._inductor.decomposition import _override_native_dropout_decomp
        _override_native_dropout_decomp()
        fast_random_decomps.cache_clear()
        if change == 'lossgrad':
            # The CI performance step differentiates only pred[0] (loss). Preserve logits' values for collection.
            from functools import wraps
            from transformers import ElectraForCausalLM
            assert '--performance' in args and '--training' in args and '--collect-outputs' not in args
            original = ElectraForCausalLM.forward
            @wraps(original)
            def forward(self, *inputs, **kwargs):
                result = original(self, *inputs, **kwargs)
                result.logits = result.logits.detach()
                return result
            ElectraForCausalLM.forward = forward
    else:
        raise ValueError(change)
    runpy.run_path(entry, run_name='__main__')

if __name__ == '__main__':
    run()
