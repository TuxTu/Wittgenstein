"""Decode graphs with edits and reads in them (witt/backends/serving/graph.py),
on the CPU.

A CUDA graph is a fixed sequence of kernels on fixed buffers. Here recording is
running the toy model's forward in the graph's context, and replaying is running
it there again: the same arithmetic on the same buffers, filled for the step. The
eager path, itself tested against the definitions, says what must come out.
test_engine_graphs.py does this with an engine's real graphs.
"""
import random

import pytest
import torch

from conftest import taken
from test_runtime_cpu import KINDS, _group, _matrix, _row
from test_serving_hooks import SITES, D, FusedRuntime, L, setup  # noqa: F401 — a fixture
from witt import edits
from witt.backends.serving.forward import SiteWork, apply_plain, apply_stream
from witt.backends.serving.graph import EditGraph, fit, shape_of, slots_of
from witt.backends.serving.store import bundle_rid, new_bundle
from witt.wire import Positions, WireOp, WireProgram, WireRead


# -- one slot ------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cols", [None, (2, 6)])
@pytest.mark.parametrize("kind", KINDS)
def test_a_slot_computes_what_the_eager_kernel_does(kind, cols, dtype):
    """Every kind of edit, as the value itself and as contribution + residual, few
    and many rows: bit for bit (a matrix product's last bit depends on how many
    rows it takes), and bit for bit in the rows left alone."""
    if kind == "route" and cols is not None:
        return                                            # takes the whole row
    torch.manual_seed(0)
    width = 8 if cols is None else cols[1] - cols[0]
    matrix, _ = _matrix(kind, width, 0)

    def value():
        v = _row(kind, width) if kind in edits.ROW_VALUED else None
        return v if v is None or kind == "mul" else v.to(dtype)
    for slices in (True, False):
        g = _group(kind, [(0, 1, value()), (3, 4, value()), (5, 7, value())],
                   scale=1.7, matrix=matrix, cols=cols, slices=slices)
        graph = EditGraph(12, (((0, "x"), tuple(k for k, _ in slots_of(SiteWork([g]))), False),))
        (slot,) = graph.slots[0, "x"]
        for parts in (1, 2):
            before = [torch.randn(12, 8).to(dtype) for _ in range(parts)]
            want, got = [t.clone() for t in before], [t.clone() for t in before]
            work = SiteWork([g])
            apply_plain(*want, g) if parts == 1 else apply_stream(*want, g)
            graph._run((0, "x"), *[torch.zeros(12, 8, dtype=dtype) for _ in range(parts)])     # warm-up
            slot.clear()
            slot.write(slots_of(work)[0][1][0])
            graph._run((0, "x"), *got)
            for a, b, x in zip(got, want, before):
                if kind in edits.DEPENDENT:
                    torch.testing.assert_close(a, b, msg=str((slices, parts)))
                else:
                    assert torch.equal(a, b), (slices, parts)
                assert torch.equal(a[[1, 2, 4, 7, 11]], x[[1, 2, 4, 7, 11]])


def test_which_slots_run_which_edits():
    add, mul, clamp = ("add",), ("mul",), ("clamp", (2, 10), None)
    assert fit((), (add,)) == [] and fit((add,), (add, mul)) == [0]
    assert fit((mul,), (add, mul, add)) == [1] and fit((add, add), (add, mul, add)) == [0, 2]
    assert fit((mul, add), (add, mul)) is None             # the order counts
    assert fit((clamp,), (("clamp", (3, 10), None),)) is None


# -- whole steps on the toy model -------------------------------------------------------------

class Engine(FusedRuntime):
    """Decodes the toy model, one row a request, with "graphs" of these sizes."""

    def __init__(self, runner, store, after=0, sizes=(1, 2, 4, 8, 16)):
        super().__init__()
        self.runner, self.sizes, self.program_store = runner, sizes, store
        self.graphs.after = after
        self.graphs.off = after is None
        self.log = []                                      # per step: "engine", "eager" or a graph's size
        self.dropped = []
        self.attach(runner)

    def graph_sizes(self):
        return self.sizes

    def forward(self, ids, ctx):
        self.ctx = ctx
        try:
            with torch.no_grad():
                self.runner.model.model(ids)
        finally:
            self.ctx = None

    def record_graph(self, graph):
        for _ in range(2):
            graph.begin_run()
            self.forward(torch.zeros(graph.size, dtype=torch.long), graph.context())

    def drop_graph(self, graph):
        self.dropped.append(graph)

    def submit(self, programs):
        b = new_bundle()
        wids = [bundle_rid(b, i) for i in range(len(programs))]
        self.program_store.put_bundle(b, {w: p for w, p in zip(wids, programs) if p is not None})
        return [w if p is not None else None for w, p in zip(wids, programs)]

    def step(self, batch):
        """``batch``: (witt id or None, position, token) per request."""
        ids = torch.tensor([t for _, _, t in batch])
        ctx = self.begin_forward([w for w, _, _ in batch], [(i, p, 1) for i, (_, p, _) in enumerate(batch)])
        graph = None if ctx is None else self.graph_for(ctx, len(batch))
        self.log.append("engine" if ctx is None else "eager" if graph is None else graph.size)
        if graph is None:
            self.forward(ids, ctx)
        else:                                              # padded, as an engine pads
            padded = torch.full((graph.size,), 7)
            padded[:len(ids)] = ids
            self.forward(padded, graph.context())
        if ctx is not None:
            self.end_forward(ctx)

    def results(self, wids, limit):
        return list(taken(self.finish_many([(w, limit) for w in wids if w is not None])).values())


def decode(rt, programs, steps, first=3, tokens=None):
    wids = rt.submit(programs)
    for p in range(first, first + steps):
        rt.step([(w, p, tokens(i, p) if tokens else (5 * i + 3 * p) % 50) for i, w in enumerate(wids)])
    return rt.results(wids, first + steps)


def reads(start=0):
    return [WireRead(s, int(s.split(".")[1]), s.split(".")[0], Positions.range(start, None)) for s in SITES]


def same(got, want):
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.keys() == w.keys()
        for name in w:
            assert torch.equal(g[name][0], w[name][0]), name         # the same positions
            torch.testing.assert_close(g[name][1], w[name][1], rtol=1e-5, atol=1e-6, msg=name)


MODEL_KINDS = [k for k in KINDS if k != "route"]           # the toy model has no router


@pytest.mark.parametrize("module", ["embed", "attn_z", "attn_out", "resid_mid", "mlp_act", "mlp_out",
                                    "resid_post", "final_norm"])
def test_every_kind_at_every_module_as_in_an_eager_step(setup, module):  # noqa: F811
    m, runner, store = setup
    torch.manual_seed(1)
    layer = {"embed": 0, "final_norm": L - 1}.get(module, 1)
    width = 24 if module == "mlp_act" else D
    for kind in MODEL_KINDS:
        matrix, _ = _matrix(kind, width, 0)
        value = matrix if matrix is not None else _row(kind, width) if kind in edits.ROW_VALUED else None
        op = WireOp(layer, module, Positions.range(4, None), kind, value=value, scale=0.5)
        extra = [WireRead("here", layer, module, Positions.range(0, None))] if f"{module}.{layer}" not in SITES else []
        programs = [WireProgram(ops=[op], reads=reads() + extra), None, WireProgram(reads=reads())]
        eager, graphs = Engine(runner, store, after=None), Engine(runner, store)
        want, got = decode(eager, programs, 4), decode(graphs, programs, 4)
        assert set(eager.log) == {"eager"} and set(graphs.log) == {4}, kind
        same(got, want)


def test_the_neighbours_of_an_edit_are_bitwise_what_they_were(setup):  # noqa: F811
    """In a graph of the same size, with and without the first request's edits."""
    m, runner, store = setup
    torch.manual_seed(2)
    for kind in MODEL_KINDS:
        matrix, _ = _matrix(kind, D, 0)
        value = matrix if matrix is not None else _row(kind, D) if kind in edits.ROW_VALUED else None
        ops = [WireOp(1, site, Positions.range(3, None), kind, value=value, scale=3.0)
               for site in ("attn_out", "resid_mid", "resid_post")]
        read = WireProgram(reads=reads())
        plain = decode(Engine(runner, store), [read, read, None, read], 3)
        beside = decode(Engine(runner, store), [WireProgram(ops=ops, reads=reads()), read, None, read], 3)
        assert not torch.equal(beside[0]["resid_post.1"][1], plain[0]["resid_post.1"][1])
        for got, want in zip(beside[1:], plain[1:]):
            for name in want:
                assert torch.equal(got[name][1], want[name][1]), (kind, name)


def test_random_programs_and_batches(setup):  # noqa: F811
    """Requests that come and go, each with random edits (of several kinds at one
    place, on some tokens only) and reads: every step in a graph gives what the
    eager step gives."""
    m, runner, store = setup
    modules = ["attn_out", "resid_mid", "mlp_out", "resid_post", "attn_z"]
    for seed in range(12):
        rng = random.Random(seed)
        torch.manual_seed(seed)

        def program():
            ops = []
            for _ in range(rng.randint(0, 4)):
                kind = rng.choice(MODEL_KINDS)
                cols = rng.choice([None, None, (2, 9)])
                width = D if cols is None else 7
                matrix, _ = _matrix(kind, width, rng.randint(0, 2))
                value = matrix if matrix is not None else _row(kind, width) if kind in edits.ROW_VALUED else None
                a = rng.randint(3, 8)
                where = rng.choice([Positions.range(a, None), Positions.range(a, a + 2)])
                if where.count is not None and value is not None and matrix is None and rng.random() < 0.5:
                    value = _row(kind, where.count, width)
                ops.append(WireOp(rng.randrange(L), rng.choice(modules), where, kind, value=value,
                                  scale=1.5, cols=cols))
            some = [r for r in reads(rng.randint(0, 6)) if rng.random() < 0.4]
            return WireProgram(ops=ops, reads=some)
        requests = [None if rng.random() < 0.2 else program() for _ in range(7)]
        batches = [b for _ in range(4) for b in 3 * [sorted(rng.sample(range(7), rng.randint(1, 7)))]]
        out = []
        for after in (None, 0, 2):
            rt = Engine(runner, store, after=after)
            wids, at = rt.submit(requests), [3] * 7
            for batch in batches:
                rt.step([(wids[i], at[i], (11 * i + at[i]) % 50) for i in batch])
                for i in batch:
                    at[i] += 1
            out.append([rt.results([w], n)[0] for w, n in zip(wids, at) if w is not None and w in rt.states])
            assert after != 0 or "eager" not in rt.log
        same(out[1], out[0])
        same(out[2], out[0])


def test_a_state_fed_back_as_the_next_input(setup):  # noqa: F811
    """A latent step's input is the last step's state: the plan stays the same
    from step to step, the value does not."""
    m, runner, store = setup
    prog = WireProgram(ops=[WireOp(0, "embed", Positions.range(4, None), "feedback",
                                   source=(L - 1, "final_norm"))], reads=reads())
    want = decode(Engine(runner, store, after=None), [prog, None, prog], 6)
    rt = Engine(runner, store)
    got = decode(rt, [prog, None, prog], 6)
    assert set(rt.log) == {4}
    same(got, want)
    embed, final = got[0]["embed.0"][1], got[0][f"final_norm.{L - 1}"][1]
    torch.testing.assert_close(embed[1:], final[:-1])


# -- which steps get a graph --------------------------------------------------------------------

def add(layer, module="resid_post", start=4):
    return WireProgram(ops=[WireOp(layer, module, Positions.range(start, None), "add", value=torch.ones(D))])


def test_steps_without_work_are_the_engines_own(setup):  # noqa: F811
    """An edit of the prompt's tokens leaves nothing to do while decoding."""
    m, runner, store = setup
    rt = Engine(runner, store)
    prompt = WireProgram(ops=[WireOp(1, "resid_post", Positions.range(0, 3), "add", value=torch.ones(D))],
                         reads=[WireRead("h", 1, "resid_post", Positions.range(0, 3))])
    wids = rt.submit([prompt])
    rt.step([(wids[0], 2, 5)])                              # its last prompt token
    for p in range(3, 8):
        rt.step([(wids[0], p, 5)])
    assert rt.log == [1] + ["engine"] * 5
    (res,) = rt.results(wids, 8)
    assert res["h"][1].shape == (1, D)


def test_a_graph_is_recorded_when_a_kind_of_step_keeps_coming(setup):  # noqa: F811
    m, runner, store = setup
    rt = Engine(runner, store, after=3)
    decode(rt, [add(1)], 7)                                 # the edit starts at the second step
    assert rt.log == ["engine", "eager", "eager", "eager", 1, 1, 1]
    del rt.log[:]
    decode(rt, [add(1)], 3)                                 # another request, other values: the same graph
    assert rt.log == ["engine", 1, 1] and rt.graphs.recorded == 1


def test_going_through_the_layers_takes_two_graphs(setup):  # noqa: F811
    """The same edit at a second layer: one graph with every layer, for the rest."""
    m, runner, store = setup
    rt = Engine(runner, store)
    for layer in (1, 0, 2, 1):
        decode(rt, [add(layer)], 3)
    assert rt.graphs.recorded == 2 and set(rt.log) == {"engine", 1}
    assert [len(g.places) for g in rt.graphs.graphs] == [1, L]


def test_a_batch_that_grows_or_shrinks(setup):  # noqa: F811
    m, runner, store = setup
    rt = Engine(runner, store)
    for n in range(1, 17):                                  # not at every size on the way
        decode(rt, [add(1, start=0)] * n, 1)
    assert sorted(g.size for g in rt.graphs.graphs) == [1, 4, 16]
    small = Engine(runner, store)
    decode(small, [add(1, start=0)] * 16, 1)
    decode(small, [add(1, start=0)], small.graphs.SHRINK + 3)
    assert small.log[1:] == [16] * small.graphs.SHRINK + [1] * 3     # too large, until it is worth another
    decode(small, [add(1, start=0)] * 17, 1)
    assert small.log[-1] == "eager"                          # beyond the engine's own sizes


def test_a_recording_that_misses_a_place_or_fails_leaves_steps_eager(setup, monkeypatch):  # noqa: F811
    m, runner, store = setup
    for broken in ("missed", "raises", "elsewhere"):
        rt = Engine(runner, store)
        if broken == "missed":
            monkeypatch.setattr(rt, "record_graph", lambda graph: graph.begin_run())
        elif broken == "raises":
            def fail(graph):
                raise RuntimeError("out of memory")
            monkeypatch.setattr(rt, "record_graph", fail)
        else:                                               # another GPU could not
            monkeypatch.setattr(rt, "agreed", lambda ok: False)
        prog = WireProgram(ops=add(1, start=0).ops, reads=reads())
        got = decode(rt, [prog], 5)
        assert rt.log == ["eager"] * 5 and not rt.graphs.graphs and len(rt.dropped) == 1, broken
        same(got, decode(Engine(runner, store, after=None), [prog], 5))


def test_the_longest_unused_graph_goes(setup, monkeypatch):  # noqa: F811
    m, runner, store = setup
    rt = Engine(runner, store)
    monkeypatch.setattr(rt.graphs, "KEEP", 2)
    a, b, c = add(1), add(1, "attn_out"), add(1, "mlp_out")
    for prog in (a, b, a, c):
        decode(rt, [prog], 3)
    assert [next(iter(g.places)) for g in rt.dropped] == [(1, "attn_out")]
    assert not rt.dropped[0].alive and len(rt.graphs.graphs) == 2


def test_a_matrix_for_every_request(setup, monkeypatch):  # noqa: F811
    """Each request's own matrix runs in one slot, whatever their number; matrices
    that would take too much memory leave their steps eager."""
    m, runner, store = setup

    def batch(kind, n):
        return [WireProgram(ops=[WireOp(1, "resid_post", Positions.range(0, None), kind,
                                        value=_matrix(kind, D, seed)[0])], reads=reads()) for seed in range(n)]
    for kind in edits.DEPENDENT:
        if kind == "route":                                   # the toy model has no router
            continue
        rt = Engine(runner, store)
        got = decode(rt, batch(kind, 7), 3)
        assert rt.log == [8] * 3 and [len(k) for _, k, _ in rt.graphs.graphs[0].shape if k] == [1], kind
        same(got, decode(Engine(runner, store, after=None), batch(kind, 7), 3))
    rt = Engine(runner, store)
    monkeypatch.setattr(rt.graphs, "KEEP_BYTES", 4 * 8 * 2 * (D + 2) - 1)     # a byte less than eight take
    decode(rt, batch("clamp", 4), 2)
    decode(rt, batch("clamp", 7), 2)
    assert rt.log == [4] * 2 + ["eager"] * 2


def test_equal_matrices_are_one_edit(setup):  # noqa: F811
    """Made anew for each request, as in a loop over prompts: one group in every forward."""
    m, runner, store = setup
    rt = Engine(runner, store, after=None)
    seeds = [0, 0, 1, 0, 1]
    wids = rt.submit([WireProgram(ops=[WireOp(1, "resid_post", Positions.range(0, None), "clamp",
                                              value=_matrix("clamp", D, seed)[0])]) for seed in seeds])
    ctx = rt.begin_forward(wids, [(i, 3, 1) for i in range(len(seeds))])
    groups = ctx.sites[1, "resid_post"].groups
    assert [[lo for lo, _, _ in g.segs] for g in groups] == [[0, 1, 3], [2, 4]]


def test_values_are_let_go_when_no_request_is_left(setup):  # noqa: F811
    m, runner, store = setup
    rt = Engine(runner, store)
    decode(rt, [add(1)], 3)
    assert all(g._filled is None for g in rt.graphs.graphs)


def test_the_shape_of_a_step(setup):  # noqa: F811
    m, runner, store = setup
    rt = Engine(runner, store)
    w = rt.submit([WireProgram(ops=add(1).ops + [WireOp(1, "resid_post", Positions.range(0, None), "scale", scale=2.0)],
                               reads=[WireRead("h", 2, "attn_out", Positions.range(0, None))])])
    ctx = rt.begin_forward(w, [(0, 5, 1)])
    assert shape_of(ctx.sites) == (((1, "resid_post"), (("add",), ("mul",)), False), ((2, "attn_out"), (), True))


class Rotary(torch.nn.Module):
    """As vLLM's rotary embedding: run uncompiled, it converts its table and keeps the copy."""

    def __init__(self):
        super().__init__()
        self.register_buffer("table", torch.arange(4.0))
        self.register_buffer("unused", None)

    def forward(self, x):
        if self.table.dtype != x.dtype:
            self.table = self.table.to(x.dtype)
        return x * self.table


def test_an_uncompiled_step_leaves_the_model_the_tables_the_engines_graphs_read():
    from witt.backends.vllm.plugin import OwnTables
    model = torch.nn.Sequential(Rotary(), Rotary())
    theirs, tables, before = [m.table for m in model], OwnTables(model), None
    for _ in range(2):
        tables.put()
        model(torch.ones(4, dtype=torch.bfloat16))
        ours = [m.table for m in model]
        tables.take()
        assert all(m.table is t for m, t in zip(model, theirs)) and ours[0].dtype == torch.bfloat16
        assert before is None or all(a is b for a, b in zip(ours, before))      # converted once: witt's graphs read it
        before = ours
