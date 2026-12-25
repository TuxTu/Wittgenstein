"""Decode graphs with edits and reads in them (witt/backends/serving/graph.py), in
the serving engine itself (WITT_SERVING=sglang|vllm): it records one while it
serves, replays it, and everything else stays as it was. The arithmetic and the
policy are tested on the CPU, in test_decode_graphs.py."""
import json
import os

import pytest
import torch

from conftest import HAS_CUDA, SERVING, at, encode, serving_args
from test_runtime_cpu import _matrix
from witt import edits
from witt.backends.base import BackendRequest
from witt.backends.serving.graph import ENV_GRAPH_AFTER, free, keeping
from witt.transforms import Transform
from witt.wire import Positions, WireOp, WireProgram, WireRead

pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="needs a usable CUDA GPU")
pytest.importorskip(SERVING)

_ARGS = json.loads(os.environ.get("WITT_ENGINE_ARGS", "{}"))
if _ARGS.get("disable_cuda_graph") or _ARGS.get("enforce_eager"):
    pytest.skip("this engine decodes without CUDA graphs", allow_module_level=True)

#: Eager steps of a kind before its graph, in this engine; and the tokens to generate for
#: that many decode steps: a kind's first run is all eager, its second all in a graph.
AFTER = 4
N = AFTER + 1


@pytest.fixture(scope="module")
def eng(model_name):
    from witt.backends import serving_engine
    before = os.environ.get(ENV_GRAPH_AFTER)
    os.environ[ENV_GRAPH_AFTER] = str(AFTER)
    # No prefix cache: a rerun recomputes its prompt the same way, so clean runs
    # can be compared bitwise.
    no_cache = {"disable_radix_cache": True} if SERVING == "sglang" else {"enable_prefix_caching": False}
    backend = serving_engine(SERVING)(model_name, dtype="bfloat16", **serving_args(0.3, **no_cache))
    yield backend
    backend.close()
    os.environ.pop(ENV_GRAPH_AFTER) if before is None else os.environ.update({ENV_GRAPH_AFTER: before})


def run(backend, ids, program=None, n=0):
    return backend.execute([BackendRequest(ids, program or WireProgram(), max_new_tokens=n)])[0]


def same_tokens(eng, a, b, ops=(), ids=None):
    """How many of two runs' tokens agree. Two candidates can be closer than bf16
    resolves (random weights, and an expert's rounding depends on the batch): the
    runs may part there, and only there, by the engine's own logits."""
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(b))
    if k < len(b):
        before = list(ids or PROMPT_IDS) + list(b[:k])
        z = run(eng, before, WireProgram(ops=list(ops), reads=[
            WireRead("z", eng.spec.n_layers - 1, "logits", Positions.list([len(before) - 1]))])).result["z"][0].float()
        gap = abs(float(z[a[k]] - z[b[k]]))
        assert gap <= 0.05 * float(z.std()), f"token {k}: {a[k]} and {b[k]} are {gap:.3f} apart, spread {float(z.std()):.3f}"
    return k


def agree(eng, a, b, prog, tol=0.02):
    """Two runs of one program: the same tokens (``same_tokens``), and the same
    reads up to bf16's rounding. Returns how many tokens agreed."""
    k = same_tokens(eng, a.output_ids, b.output_ids, prog.ops)
    for name in b.result.reads:
        pos = b.result.positions(name)
        assert a.result.positions(name).tolist() == pos.tolist(), name
        same = pos < len(PROMPT_IDS) + k                    # rows of equal tokens
        close(a.result[name][same], b.result[name][same], name, tol)
    return k


def close(a, b, name, tol):
    a, b = a.float(), b.float()
    assert float((a - b).norm() / b.norm().clamp_min(1e-6)) < tol, name


PROMPT_IDS: list = []


@pytest.fixture(autouse=True)
def prompt(tokenizer):
    PROMPT_IDS[:] = encode(tokenizer, "I think the weather today is")


#: Every kind of edit, at a place where no other test here has that kind of step.
CASES = {"add": "resid_post", "scale": "resid_post", "set": "resid_post", "mul": "attn_out", "put": "attn_out",
         "project_out": "resid_post", "lowrank": "resid_mid", "clamp": "resid_post", "add_normed": "resid_post",
         "feature_set": "resid_post", "feature_scale": "mlp_out", "route": "router_logits"}
assert set(CASES) == {k for k, v in edits.KIND.items() if v.value in ("rows", "none") or v.dependent}


@pytest.mark.parametrize("kind", CASES)
def test_every_kind_the_same_eagerly_and_in_a_graph(eng, kind):
    module, spec = CASES[kind], eng.spec
    layers = [l for l in range(at(spec, 0.4), spec.n_layers) if spec.missing(l, module) is None]
    if not layers:
        pytest.skip(f"this model has no {module}")
    l, P, width = layers[0], len(PROMPT_IDS), spec.feature_dim(module)
    reads = [WireRead("here", l, module, Positions.range(0, None)),
             WireRead("last", spec.n_layers - 1, "resid_post", Positions.range(P, None))]
    # The first new token's row, before the edit; and a value that changes it (a
    # random feature may not fire on it, a random bound may not bind).
    row = run(eng, PROMPT_IDS, WireProgram(reads=reads), N).result["here"][P:P + 1].float()
    for seed in range(20):
        value = _matrix(kind, width, seed)[0]
        if value is None and kind != "scale":
            value = torch.randn(width, generator=torch.Generator().manual_seed(seed))
            if kind == "put":
                value = value.masked_fill(value > 0.2, float("nan"))
        want = edits.apply(kind, row, value, scale=1.3)
        if float((want - row).norm() / row.norm()) > 0.05:
            break
    else:
        raise AssertionError(f"no {kind} of twenty changes this row")
    prog = WireProgram(ops=[WireOp(l, module, Positions.range(P, None), kind, value=value, scale=1.3)], reads=reads)
    eager, graph = run(eng, PROMPT_IDS, prog, N), run(eng, PROMPT_IDS, prog, N)
    assert (eager.meta["graph_forwards"], graph.meta["graph_forwards"]) == (0, AFTER)
    agree(eng, graph, eager, prog, tol=0.05)
    close(graph.result["here"][P:P + 1], want, "by its definition", 0.03)


def test_an_edit_of_the_prompt_leaves_decoding_to_the_engine(eng):
    P, l = len(PROMPT_IDS), at(eng.spec, 0.4)
    v = torch.randn(eng.spec.hidden_size, generator=torch.Generator().manual_seed(0)) * 8
    op = WireOp(l, "resid_post", Positions.list([P - 1]), "add", value=v)
    prompt_only = WireProgram(ops=[op], reads=[WireRead("h", l, "resid_mid", Positions.range(0, P))])
    res = run(eng, PROMPT_IDS, prompt_only, N)
    assert res.meta["graph_forwards"] == 0 and res.meta["eager_forwards"] <= 1       # the prefill
    watched = run(eng, PROMPT_IDS, WireProgram(ops=[op], reads=[
        WireRead("h", l, "resid_mid", Positions.range(0, None))]), N)
    assert watched.meta["graph_forwards"] + watched.meta["eager_forwards"] >= AFTER
    same_tokens(eng, res.output_ids, watched.output_ids, [op])
    assert torch.equal(res.result["h"], watched.result["h"][:P])


def steering(spec, P, scale=8.0):
    v = torch.randn(spec.hidden_size, generator=torch.Generator().manual_seed(0)) * scale
    l = at(spec, 0.4)
    return WireProgram(
        ops=[WireOp(l, "resid_post", Positions.range(P, None), "add", value=v),
             WireOp(at(spec, 0.6), "attn_out", Positions.range(P, None), "add", value=v / 4)],
        reads=[WireRead("post", at(spec, 0.7), "resid_post", Positions.range(0, None)),
               WireRead("mid", at(spec, 0.7), "resid_mid", Positions.range(0, None)),
               WireRead("att", at(spec, 0.6), "attn_out", Positions.range(P, None))])


def test_a_generation_that_moves_into_a_graph_on_its_way(eng, torch32):
    """Eager steps, then a recording, then the graph, within one generation: every
    row as the fp32 torch backend has it."""
    P = len(PROMPT_IDS)
    prog = steering(eng.spec, P)
    res, want = run(eng, PROMPT_IDS, prog, 10), run(torch32, PROMPT_IDS, prog, 10)
    assert res.meta["graph_forwards"] == 9 - AFTER
    k = next((i for i, (a, b) in enumerate(zip(res.output_ids, want.output_ids)) if a != b), 10)
    rows = P + max(0, k - 1)
    for name in ("post", "mid"):
        close(res.result[name][:rows], want.result[name][:rows], name, 0.05)
    again = run(eng, PROMPT_IDS, prog, 10)
    assert again.meta["graph_forwards"] == 9
    agree(eng, again, res, prog)


def test_reads_reduced_in_the_engine(eng):
    """Logits, their top tokens, and the lens: computed from what the graph kept."""
    last, l, every = eng.spec.n_layers - 1, at(eng.spec, 0.5), Positions.range(0, None)
    prog = WireProgram(reads=[
        WireRead("z", last, "logits", every, transform=Transform.gather([5, 77, 300])),
        WireRead("top", last, "logits", every, transform=Transform.topk(3)),
        WireRead("lens", l, "resid_post", every, transform=Transform.lens(then=Transform.gather([5, 77, 300]))),
        WireRead("few", l, "resid_post", every, cols=(3, 9))])
    eager, graph = run(eng, PROMPT_IDS, prog, N), run(eng, PROMPT_IDS, prog, N)
    assert (eager.meta["graph_forwards"], graph.meta["graph_forwards"]) == (0, AFTER)
    rows = len(PROMPT_IDS) + same_tokens(eng, graph.output_ids, eager.output_ids) - 1
    for name in ("z", "lens", "few"):
        close(graph.result[name][:rows], eager.result[name][:rows], name, 0.05)


def test_a_matrix_for_every_request(eng):
    """Eight requests, each removing two directions of its own: one graph, and each
    row as its own request's matrix makes it."""
    l, P, d = at(eng.spec, 0.4), len(PROMPT_IDS), eng.spec.hidden_size
    bases = [_matrix("project_out", d, seed)[0] for seed in range(8)]

    def requests():
        return [BackendRequest(PROMPT_IDS, WireProgram(
            ops=[WireOp(l, "resid_mid", Positions.range(P, None), "project_out", value=b)],
            reads=[WireRead("h", l, "resid_mid", Positions.range(P, None))]), max_new_tokens=N) for b in bases]
    row = run(eng, PROMPT_IDS, WireProgram(reads=requests()[0].program.reads), N).result["h"][:1].float()
    for steps in (0, AFTER):
        out = eng.execute(requests())
        if SERVING == "sglang":                             # vLLM may start some of them a step later
            assert [r.meta["graph_forwards"] for r in out] == [steps] * 8
        for r, b in zip(out, bases):
            h = r.result["h"].float()
            assert float((h @ b.T).norm() / h.norm()) < 0.01            # its own directions are gone
            close(h[:1], edits.apply("project_out", row, b), "by its definition", 0.03)


def test_going_through_the_layers(eng):
    """The same steering at one layer after another: two recordings, then none."""
    spec, P = eng.spec, len(PROMPT_IDS)
    v = torch.randn(spec.hidden_size, generator=torch.Generator().manual_seed(1))
    counts, recorded = [], []
    for l in list(range(spec.n_layers))[:6]:
        res = run(eng, PROMPT_IDS, WireProgram(ops=[
            WireOp(l, "mlp_out", Positions.range(P, None), "add", value=v)]), N + 1)
        counts.append(res.meta["graph_forwards"])
        recorded.append(res.meta["runtime_totals"]["graphs_recorded"])
    assert counts == [1] + [AFTER + 1] * (len(counts) - 1) and recorded[-1] - recorded[0] == 1


def test_a_batch_that_grows(eng):
    """More requests than the graph was recorded for: another one, for more."""
    spec, P = eng.spec, len(PROMPT_IDS)
    v = torch.randn(spec.hidden_size, generator=torch.Generator().manual_seed(2)) * 4
    op = WireOp(at(spec, 0.5), "resid_mid", Positions.range(P, None), "add", value=v)

    def requests(n):
        return [BackendRequest(PROMPT_IDS, WireProgram(ops=[op]), max_new_tokens=8) for _ in range(n)]
    alone = eng.execute(requests(1))[0]
    for n in (1, 3, 9, 2):
        out = eng.execute(requests(n))
        assert all(r.meta["graph_forwards"] >= 5 for r in out), n
        for r in out:                                       # what one alone says
            same_tokens(eng, r.output_ids, alone.output_ids, [op])


def test_clean_requests_after_edits_are_unaffected(eng, tokenizer):
    """The same tokens as before any edit ran. Beside an edited request, an
    ordinary one runs in witt's graph, not in the engine's own (compiled) one:
    other kernels, so where two tokens nearly tie bf16 may pick the other, and
    with experts or a recurrent state more than that. Then it must get what it
    gets beside a request steered by next to nothing, by the same kernels. By
    itself it is in the engine's own again, and the same to the bit."""
    ids = encode(tokenizer, "The capital of France is")

    def clean():
        return BackendRequest(ids, WireProgram(), max_new_tokens=8)

    def beside(scale):
        return eng.execute([BackendRequest(ids, steering(eng.spec, len(ids), scale), max_new_tokens=8), clean()])

    alone_before = eng.execute([clean()])[0].output_ids
    pair_before = eng.execute([clean(), clean()])[1].output_ids
    for _ in range(3):                                      # eager, recording, in the graph
        steered, neighbour = (r.output_ids for r in beside(50.0))
        assert steered != alone_before                      # the steering bites
        if neighbour != beside(1e-9)[1].output_ids:         # its neighbour does not change
            same_tokens(eng, neighbour, pair_before, ids=ids)
        assert eng.execute([clean()])[0].output_ids == alone_before            # nor anything after
        same_tokens(eng, eng.execute([clean(), clean()])[1].output_ids, pair_before, ids=ids)


def test_a_neighbours_states_are_what_they_were(eng, tokenizer):
    """Beside a request steered hard, and beside one steered by next to nothing,
    in the same graph: every state of the other request, up to bf16's rounding
    (vLLM may start the two in one step or in two), which 50 randn is far from."""
    ids, spec = encode(tokenizer, "The capital of France is"), eng.spec
    reads = [WireRead(str(l), l, "resid_post", Positions.range(0, None)) for l in range(spec.n_layers)]

    def beside(scale):
        return eng.execute([BackendRequest(ids, steering(spec, len(ids), scale), max_new_tokens=8),
                            BackendRequest(ids, WireProgram(reads=reads), max_new_tokens=8)])[1]
    want = beside(1e-9)
    for _ in range(2):
        got = beside(50.0)
        rows = len(ids) + same_tokens(eng, got.output_ids, want.output_ids, ids=ids) - 1
        for r in reads:
            close(got.result[r.name][:rows], want.result[r.name][:rows], r.name, 0.02)


def test_a_freed_graph_takes_nothing_from_the_others():
    """cuBLAS keeps partial sums in a scratch buffer that belongs to the stream, so to
    every graph recorded there. ``free`` leaves it alone; PyTorch's destructor does not."""
    stream, pool = torch.cuda.Stream(), torch.cuda.graph_pool_handle()
    m, x = (torch.randn(n, 256, device="cuda", dtype=torch.bfloat16) for n in (1024, 4))

    def record():
        with torch.cuda.stream(stream):
            x @ m.T                                         # asks for the buffer
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                x @ m.T
    first, second = [], []
    with keeping(first):
        record()
    held = torch.cuda.memory_allocated()

    def gone() -> bool:
        return held - torch.cuda.memory_allocated() > 1 << 22        # the buffer has 8 MB
    with keeping(second):
        record()
    assert len(first) == len(second) == 1
    free(second)
    assert second == [] and not gone()
    first[0].replay()
    torch.cuda.synchronize()
    free(first)
    assert not gone()
    record()                                                # destroyed by PyTorch right away
    assert gone(), "PyTorch no longer frees the buffer: `keeping` is not needed any more"
