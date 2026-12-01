"""CUDA-graph-resident decode edits: adds and reads inside the serving engine's
decode graphs (WITT_SERVING=sglang|vllm)."""
import pytest
import torch

from conftest import HAS_CUDA, SERVING, at, encode, serving_args
from witt.backends.base import BackendRequest
from witt.wire import Positions, WireOp, WireProgram, WireRead

pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="needs a usable CUDA GPU")
pytest.importorskip(SERVING)


@pytest.fixture(scope="module")
def eng(model_name):
    from witt.backends import serving_engine
    # No prefix cache: a rerun recomputes its prompt the same way, so clean runs
    # can be compared bitwise.
    no_cache = {"disable_radix_cache": True} if SERVING == "sglang" else {"enable_prefix_caching": False}
    backend = serving_engine(SERVING)(model_name, graph_sites={
        "embed": "all", "attn_out": "all", "resid_mid": "all", "resid_post": "all"},
        dtype="bfloat16", **serving_args(0.3, **no_cache))
    yield backend
    backend.close()


def run(backend, ids, program=None, n=0):
    return backend.execute([BackendRequest(ids, program or WireProgram(), max_new_tokens=n)])[0]


def steering(spec, P, scale=8.0):
    v = torch.randn(spec.hidden_size, generator=torch.Generator().manual_seed(0)) * scale
    l = at(spec, 0.4)
    return WireProgram(
        ops=[WireOp(l, "resid_post", Positions.range(P, None), "add", value=v),
             WireOp(at(spec, 0.6), "attn_out", Positions.range(P, None), "add", value=v / 4)],
        reads=[WireRead("post", at(spec, 0.7), "resid_post", Positions.range(0, None)),
               WireRead("mid", at(spec, 0.7), "resid_mid", Positions.range(0, None)),
               WireRead("att", at(spec, 0.6), "attn_out", Positions.range(P, None))])


def test_decode_steering_stays_in_cuda_graphs(eng, torch32, tokenizer):
    ids = encode(tokenizer, "I think the weather today is")
    prog = steering(eng.spec, len(ids))
    res = run(eng, ids, prog, n=8)
    assert res.meta["graph_forwards"] == 7                 # every decode step replayed a graph
    want = run(torch32, ids, prog, n=8)
    k = next((i for i, (a, b) in enumerate(zip(res.output_ids, want.output_ids)) if a != b), 8)
    rows = len(ids) + max(0, k - 1)
    for name in ("post", "mid"):
        a, b = res.result[name][:rows].float(), want.result[name][:rows].float()
        assert float((a - b).norm() / b.norm()) < 0.05, name


def test_graph_and_eager_agree(eng, tokenizer):
    """The same program, once in graphs and once forced eager (a scale-by-1 op
    is not graph-resident): same tokens, same captures up to bf16 noise."""
    ids = encode(tokenizer, "Once upon a time there was")
    prog = steering(eng.spec, len(ids))
    eager_prog = WireProgram(ops=prog.ops + [WireOp(0, "resid_post", Positions.range(0, None), "scale",
                                                    scale=1.0)], reads=prog.reads)
    g, e = run(eng, ids, prog, n=6), run(eng, ids, eager_prog, n=6)
    assert g.meta["graph_forwards"] == 5 and e.meta["graph_forwards"] == 0
    k = next((i for i, (a, b) in enumerate(zip(g.output_ids, e.output_ids)) if a != b), 6)
    assert k >= 3, (g.output_ids, e.output_ids)
    rows = len(ids) + k - 1
    for name in ("post", "mid"):
        a, b = g.result[name][:rows].float(), e.result[name][:rows].float()
        assert float((a - b).norm() / b.norm()) < 0.02, name


def test_clean_requests_after_resident_edits_are_unaffected(eng, tokenizer):
    """Bitwise, against clean runs of the same batch shape before any edit ran
    (kernels, MoE ones especially, depend on the batch size)."""
    ids = encode(tokenizer, "The capital of France is")

    def clean():
        return BackendRequest(ids, WireProgram(), max_new_tokens=8)

    alone_before = eng.execute([clean()])[0].output_ids
    pair_before = eng.execute([clean(), clean()])[1].output_ids
    steered = BackendRequest(ids, steering(eng.spec, len(ids), scale=50.0), max_new_tokens=8)
    batch = eng.execute([steered, clean()])
    assert batch[0].output_ids != alone_before              # the steering bites
    assert batch[1].output_ids == pair_before               # its neighbour, in the same graph, does not
    assert eng.execute([clean()])[0].output_ids == alone_before   # nor anything after
