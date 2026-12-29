"""Process-local compiler comparisons on the original A5 TorchBench inputs."""
import os
import runpy
import sys

import torch
from torch._inductor import config, lowering
from torch._inductor.graph import GraphLowering

aten = torch.ops.aten


def gnn_scatter(feature, degree, reuse=False):
    original = GraphLowering.call_function

    def call(self, target, args, kwargs):
        if reuse and target == aten.index.Tensor:
            x, indices = args
            if tuple(x.get_size()) == (100000, 64) and len(indices) == 1:
                assert tuple(indices[0].get_size()) == (2000000,)
                x.realize()
                print('INDEX_SOURCE', self.current_node.name, x.get_name(), flush=True)
        if target == aten.scatter_add.default and not torch.are_deterministic_algorithms_enabled():
            x, dim, idx, src = args
            shape = tuple(src.get_size())
            if (feature and shape == (2000000, 64)) or (degree and shape == (2000000,)):
                assert dim == 0 and x.get_dtype() == src.get_dtype() == torch.float32
                assert tuple(idx.get_size()) == shape and idx.get_dtype() == torch.int64
                print('SCATTER_PROBE', self.current_node.name, shape, flush=True)
                return lowering.scatter_add(x, dim, idx, src)
        return original(self, target, args, kwargs)

    GraphLowering.call_function = call


def loss_decompositions():
    from torch._decomp import get_decompositions

    ops = [aten.nll_loss_backward.default, aten._log_softmax_backward_data.default,
           aten.nll_loss_forward.default, aten._log_softmax.default]
    extra = get_decompositions(ops)
    assert set(extra) == set(ops), extra
    return extra


def with_loss():
    from torch._inductor.decomposition import select_decomp_table

    table = select_decomp_table()
    extra = loss_decompositions()
    print("LOSS_PROBE", [str(x) for x in extra if x not in table], flush=True)
    return {**table, **extra}


def electra_loss():
    from torch._inductor import compile_fx

    compile_fx.select_decomp_table = with_loss


def electra_pre_grad(graph):
    import operator
    from torch.nn import functional as F

    def op(node, fn):
        return isinstance(node, torch.fx.Node) and node.target == fn

    def zero_mask(mask):
        if not op(mask, operator.mul) or mask.args[1] != torch.finfo(torch.float32).min:
            return False
        sub = mask.args[0]
        if not op(sub, operator.sub) or sub.args[0] != 1.0:
            return False
        cast = sub.args[1]
        if not op(cast, "to") or cast.kwargs.get("dtype") != torch.float32:
            return False
        view = cast.args[0]
        if not op(view, operator.getitem) or view.args[1] != (slice(None), None, None, slice(None)):
            return False
        ones = view.args[0]
        return op(ones, torch.ones) and tuple(ones.args[0]) == (32, 512)

    count = 0
    for node in list(graph.nodes):
        if not op(node, torch.matmul) or not op(node.args[0], F.dropout):
            continue
        dropout, value = node.args
        probs = dropout.args[0]
        if not op(probs, F.softmax) or probs.kwargs.get("dim") != -1:
            continue
        assert tuple(dropout.args[1:]) == (0.1, True, False)
        add = probs.args[0]
        assert op(add, operator.add) and zero_mask(add.args[1]), add.args
        scaled = add.args[0]
        assert op(scaled, operator.truediv) and scaled.args[1] == 8.0
        scores = scaled.args[0]
        assert op(scores, torch.matmul)
        query, transposed = scores.args
        assert op(transposed, "transpose") and tuple(transposed.args[1:]) == (-1, -2)
        key = transposed.args[0]
        for qkv in (query, key, value):
            tensor = qkv.meta.get("example_value", qkv.meta.get("val"))
            assert tensor.device.type == "npu" and tensor.dtype == torch.float32
            assert tuple(tensor.shape) == (32, 4, 512, 64)
        chain = (dropout, probs, add, scaled, scores, transposed)
        assert all(len(n.users) == 1 for n in chain)
        node.target = F.scaled_dot_product_attention
        node.args = (query, key, value)
        node.kwargs = dict(dropout_p=0.1, is_causal=False, scale=0.125)
        for n in chain:
            graph.erase_node(n)
        count += 1
    if count:
        assert count == 12
        graph.lint()
        print("SDPA_PROBE", count, flush=True)


def install_sdpa():
    from torch_npu._inductor.fx_passes.graph_match_pass import AscendCustomPrePass

    original = AscendCustomPrePass.__call__

    def run(self, graph):
        result = original(self, graph)
        electra_pre_grad(graph)
        return result

    AscendCustomPrePass.__call__ = run


def allow_online():
    from torch._inductor.fx_passes import post_grad

    original = post_grad.prepare_softmax_extra_check

    def check(match):
        if original(match):
            return True
        x = match.kwargs["x"].meta["val"]
        if config.online_softmax and x.device.type == "npu" and x.dtype == torch.float32:
            if x.ndim == 3 and tuple(x.shape[:-1]) == (16, 1) and isinstance(x.shape[-1], torch.SymInt):
                print("ONLINE_PROBE", x.shape, flush=True)
                return True
        return False

    for pm_pass in post_grad.pass_patterns:
        for entries in pm_pass.patterns.values():
            for entry in entries:
                if entry.extra_check is original:
                    entry.extra_check = check
    post_grad.prepare_softmax_extra_check = check
    original_call = GraphLowering.call_function

    def call(self, target, args, kwargs):
        if target == torch.ops.prims.prepare_softmax_online.default:
            x, dim = args
            assert dim in (-1, 2) and x.get_dtype() == torch.float32
            assert tuple(x.get_size()[:-1]) == (16, 1)
            print("REDUCE_PROBE", x.get_size(), flush=True)
            return lowering.prepare_softmax_online(x, dim)
        return original_call(self, target, args, kwargs)

    GraphLowering.call_function = call


def main():
    entry, *args = sys.argv[1:]
    sys.argv = [entry, *args]
    model = args[args.index('--only') + 1]
    assert not os.environ.get('NPU_INDUCTOR_FALLBACK_LIST')
    mode = os.environ['PERF_TEST_CHANGE']
    if mode in ('agg', 'degree', 'both', 'combined'):
        assert model == 'basic_gnn_sage'
        gnn_scatter(mode != 'degree', mode != 'agg', mode == 'combined')
    elif mode in ('loss', 'directloss'):
        assert model == 'ElectraForCausalLM'
        electra_loss()
        if mode == 'directloss':
            install_sdpa()
    elif mode == 'direct':
        assert model == 'ElectraForCausalLM'
        install_sdpa()
    elif mode == 'online':
        assert model == 'cm3leon_generate'
        allow_online()
    else:
        raise ValueError(mode)
    runpy.run_path(entry, run_name='__main__')


if __name__ == '__main__':
    # Keep compile hooks importable while runpy executes the benchmark as __main__.
    from l20_probe import main as run_probe

    run_probe()
