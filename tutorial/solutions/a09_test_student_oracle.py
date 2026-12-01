"""A09, part 2 (a reference answer): the torch backend against the fp32 oracle,
where the backend's own code could be wrong while ``witt.edits`` is right.

One batch, two requests of different lengths (so one is left-padded), with a
``set`` on the stream inside a layer (an ``add`` would commute with splitting
the stream into residual + component, a ``set`` does not) and an edit at an
inner site that is also read there (ops before reads).
"""
import torch

from conftest import encode, fp32_close
from witt.backends.base import BackendRequest
from witt.wire import Positions, WireOp, WireProgram, WireRead


def test_torch_backend_matches_the_oracle_where_its_own_code_decides(torch32, oracle, tokenizer):
    spec = torch32.spec
    long = encode(tokenizer, "The Eiffel Tower is in the city of Paris, the capital of France")
    short = long[:5]
    v = torch.randn(spec.hidden_size, generator=torch.Generator().manual_seed(0))
    every = Positions.range(0, None)
    # An inner site every family has somewhere: a dense MLP's activation, or else
    # (all-MoE models) the per-head attention output.
    inner = next((m, ls[0]) for m in ("mlp_act", "attn_z") if (ls := spec.layers_with(m)))
    ops = [WireOp(1, "resid_mid", Positions.range(1, 4), "set", value=v),
           WireOp(inner[1], inner[0], every, "scale", scale=0.5)]
    reads = [WireRead("mid", 1, "resid_mid", every), WireRead("act", inner[1], inner[0], every),
             WireRead("post", spec.n_layers - 1, "resid_post", every)]
    program = WireProgram(ops=ops, reads=reads)
    got = torch32.execute([BackendRequest(long, program), BackendRequest(short, program)])
    for res, ids in zip(got, (long, short)):
        want = oracle.execute([BackendRequest(ids, program)])[0].result
        for rd in reads:
            assert fp32_close(res.result[rd.name], want[rd.name]), (len(ids), rd.name)
