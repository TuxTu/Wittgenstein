"""The engine-neutral runtime and module hooks, end to end on the CPU, on a model
built the way vLLM's (and SGLang's non-staged) decoders are: a fused add+norm
``norm(x, residual)`` before attention and before the MLP, and at the end.

Two requests share one flat batch, as in an engine forward; every site is read
and the stream is edited, against the residual stream computed by hand.
"""
from types import SimpleNamespace

import pytest
import torch
import transformers
from torch import nn

from conftest import taken
from witt.backends.serving.runtime import Runtime
from witt.backends.serving.store import ENV_STORE, Store, bundle_rid, new_bundle
from witt.core import arch
from witt.wire import Positions, WireOp, WireProgram, WireRead

D, I, V, L = 16, 24, 50, 3


class FusedNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(1 + 0.1 * torch.randn(D))

    def norm(self, s):
        return s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight

    def forward(self, x, residual=None):
        if residual is None:
            return self.norm(x)
        s = x + residual
        return self.norm(s), s


class Attn(nn.Module):                 # per token: the batch is flat, requests never mix
    def __init__(self):
        super().__init__()
        self.o_proj = nn.Linear(D, D)

    def forward(self, x):
        return self.o_proj(torch.tanh(x))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.up, self.down_proj = nn.Linear(D, I), nn.Linear(I, D)

    def forward(self, x):
        return self.down_proj(torch.relu(self.up(x)))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = FusedNorm(), FusedNorm()
        self.self_attn, self.mlp = Attn(), MLP()

    def forward(self, h, residual):
        if residual is None:
            residual = h
            h = self.input_layernorm(h)
        else:
            h, residual = self.input_layernorm(h, residual)
        h = self.self_attn(h)
        h, residual = self.post_attention_layernorm(h, residual)
        return self.mlp(h), residual


class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(V, D)
        self.layers = nn.ModuleList(Layer() for _ in range(L))
        self.norm = FusedNorm()

    def forward(self, ids):
        h, r = self.embed_tokens(ids), None
        for layer in self.layers:
            h, r = layer(h, r)
        return self.norm(h, r)[0]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model, self.lm_head = Inner(), nn.Linear(D, V, bias=False)


def reference(m: Model, ids, edit=None):
    """Every site by hand, the stream as one tensor. ``edit``: (layer, position,
    value) setting resid_post."""
    sites, s = {}, m.model.embed_tokens(ids)
    sites["embed.0"] = s.clone()
    for l, layer in enumerate(m.model.layers):
        a = layer.self_attn(layer.input_layernorm(s))
        mid = s + a
        o = layer.mlp(layer.post_attention_layernorm(mid))
        s = mid + o
        if edit is not None and edit[0] == l:
            s = s.clone()
            s[edit[1]] = edit[2]
        sites[f"attn_out.{l}"], sites[f"resid_mid.{l}"] = a, mid
        sites[f"mlp_out.{l}"], sites[f"resid_post.{l}"] = o, s
    sites[f"final_norm.{L - 1}"] = m.model.norm.norm(s)
    sites[f"logits.{L - 1}"] = m.lm_head(sites[f"final_norm.{L - 1}"])
    return sites


class FusedRuntime(Runtime):
    engine = "a CPU test engine"
    default_layout = arch.VLLM_DEFAULT


@pytest.fixture
def setup(tmp_path, monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setenv(ENV_STORE, str(tmp_path))
    m = Model().eval()
    cfg = transformers.Qwen3Config(vocab_size=V, hidden_size=D, num_hidden_layers=L,
                                   num_attention_heads=2, num_key_value_heads=2, head_dim=D // 2,
                                   intermediate_size=I)
    runner = SimpleNamespace(model=m, device="cpu", dtype=torch.float32,
                             model_config=SimpleNamespace(hf_config=cfg))
    return m, runner, Store(tmp_path)


def run(runner, store, rt, requests):
    """One flat forward over every request: plan, run with hooks, finish."""
    b = new_bundle()
    wids = [bundle_rid(b, i) for i in range(len(requests))]
    store.put_bundle(b, dict(zip(wids, (p for _, p in requests))))
    rt.attach(runner)
    layout, row = [], 0
    for ids, _ in requests:
        layout.append((row, 0, len(ids)))
        row += len(ids)
    ctx = rt.begin_forward(wids, layout)
    rt.ctx = ctx
    with torch.no_grad():
        runner.model.model(torch.cat([ids for ids, _ in requests]))
    rt.ctx = None
    rt.end_forward(ctx)
    out = taken(rt.finish_many([(w, len(ids)) for w, (ids, _) in zip(wids, requests)]))
    return [{k: rows for k, (_, rows) in out[w].items()} for w in wids]


SITES = ["embed.0"] + [f"{m}.{l}" for l in range(L)
                       for m in ("attn_out", "resid_mid", "mlp_out", "resid_post")] + \
        [f"final_norm.{L - 1}", f"logits.{L - 1}"]


def read_all(T):
    return [WireRead(s, int(s.split(".")[1]), s.split(".")[0], Positions.range(0, T)) for s in SITES]


def test_every_stream_site_matches_the_hand_computed_stream(setup):
    m, runner, store = setup
    rt = FusedRuntime()
    a, b = torch.tensor([3, 1, 4, 1, 5]), torch.tensor([9, 2, 6])
    got = run(runner, store, rt, [(a, WireProgram(reads=read_all(5))), (b, WireProgram(reads=read_all(3)))])
    with torch.no_grad():
        for ids, res in ((a, got[0]), (b, got[1])):
            want = reference(m, ids)
            for s in SITES:
                torch.testing.assert_close(res[s], want[s], rtol=1e-5, atol=1e-5, msg=s)


def test_a_stream_set_is_the_whole_stream_and_reaches_downstream(setup):
    m, runner, store = setup
    rt = FusedRuntime()
    a, b = torch.tensor([3, 1, 4, 1, 5]), torch.tensor([9, 2, 6])
    target = torch.randn(D)
    edit = WireProgram(ops=[WireOp(1, "resid_post", Positions.list([2]), "set", value=target)],
                       reads=read_all(5))
    clean = run(runner, store, rt, [(a, WireProgram(reads=read_all(5))), (b, WireProgram(reads=read_all(3)))])
    got = run(runner, store, rt, [(a, edit), (b, WireProgram(reads=read_all(3)))])
    with torch.no_grad():
        want = reference(m, a, edit=(1, 2, target))
    assert torch.equal(got[0]["resid_post.1"][2], target)
    for s in SITES:
        torch.testing.assert_close(got[0][s], want[s], rtol=1e-5, atol=1e-5, msg=s)
        assert torch.equal(got[1][s], clean[1][s]), s           # the neighbour, bitwise


def test_component_edits_and_inner_sites(setup):
    """attn_z (o_proj's input) and mlp_act (down_proj's input), and an add on a
    component, through the fused path."""
    m, runner, store = setup
    rt = FusedRuntime()
    ids = torch.tensor([7, 8, 9, 10])
    delta = torch.randn(D)
    prog = WireProgram(ops=[WireOp(0, "mlp_out", Positions.range(1, 4), "add", value=delta)],
                       reads=[WireRead("z", 1, "attn_z", Positions.range(0, 4)),
                              WireRead("act", 2, "mlp_act", Positions.range(0, 4)),
                              WireRead("post", 0, "resid_post", Positions.range(0, 4))])
    got = run(runner, store, rt, [(ids, prog)])[0]
    clean = reference(m, ids)
    want_post = clean["resid_post.0"].clone()
    want_post[1:] += delta
    torch.testing.assert_close(got["post"], want_post, rtol=1e-5, atol=1e-5)
    with torch.no_grad():
        s = want_post
        l1 = m.model.layers[1]
        z = torch.tanh(l1.input_layernorm(s))
    torch.testing.assert_close(got["z"], z, rtol=1e-5, atol=1e-5)
    assert got["act"].shape == (4, I)


def _basis(seed):
    return torch.linalg.qr(torch.randn(D, 2, generator=torch.Generator().manual_seed(seed)))[0].T.contiguous()


def test_requests_in_one_forward_keep_their_own_dependent_values(setup):
    """Two requests project out different bases at one site in one forward:
    each gets its own (a group key without the value's identity would hand the
    second request the first's basis)."""
    m, runner, store = setup
    rt = FusedRuntime()
    a, b = torch.tensor([3, 1, 4, 1, 5]), torch.tensor([9, 2, 6, 5])

    def prog(seed, T):
        return WireProgram(ops=[WireOp(1, "resid_post", Positions.range(0, T), "project_out",
                                       value=_basis(seed))], reads=read_all(T))
    together = run(runner, store, rt, [(a, prog(1, 5)), (b, prog(2, 4))])
    alone = [run(runner, store, rt, [(a, prog(1, 5))])[0], run(runner, store, rt, [(b, prog(2, 4))])[0]]
    for got, want in zip(together, alone):
        for s in SITES:
            torch.testing.assert_close(got[s], want[s], rtol=1e-5, atol=1e-5, msg=s)


def test_ops_at_one_site_apply_in_the_order_written(setup):
    m, runner, store = setup
    rt = FusedRuntime()
    ids = torch.tensor([7, 8, 9, 10])
    v, u = torch.randn(D), torch.randn(D)
    put, add = (WireOp(1, "resid_post", Positions.list([2]), "set", value=v),
                WireOp(1, "resid_post", Positions.list([2]), "add", value=u))
    reads = [WireRead("h", 1, "resid_post", Positions.range(0, 4))]
    set_then_add = run(runner, store, rt, [(ids, WireProgram(ops=[put, add], reads=reads))])[0]["h"][2]
    add_then_set = run(runner, store, rt, [(ids, WireProgram(ops=[add, put], reads=reads))])[0]["h"][2]
    torch.testing.assert_close(set_then_add, v + u)
    assert torch.equal(add_then_set, v)


def test_the_device_plan_is_reused_from_one_decode_step_to_the_next(setup):
    """Steady-state decode with a broadcast add and an activation-dependent edit
    on every generated position: one plan build, then hits."""
    m, runner, store = setup
    rt = FusedRuntime()
    P = 5
    prog = WireProgram(ops=[WireOp(1, "resid_post", Positions.range(P, None), "add", value=torch.randn(D)),
                            WireOp(2, "resid_post", Positions.range(P, None), "project_out", value=_basis(3))],
                       reads=[WireRead("h", 2, "resid_post", Positions.range(P, None))])
    b = new_bundle()
    wid = bundle_rid(b, 0)
    store.put_bundle(b, {wid: prog})
    rt.attach(runner)
    for step in range(4):
        ctx = rt.begin_forward([wid], [(0, P + step, 1)])
        rt.ctx = ctx
        with torch.no_grad():
            runner.model.model(torch.tensor([11 + step]))
        rt.ctx = None
        rt.end_forward(ctx)
    assert (rt.plan_builds, rt.plan_hits) == (1, 3)
    assert taken(rt.finish_many([(wid, P + 4)]))[wid]["h"][1].shape == (4, D)


def test_a_forward_whose_planning_fails_fails_its_requests(setup, monkeypatch):
    """No silent skip: if the device plan cannot be built, the forward's requests
    fail (the engine runs the forward unmodified)."""
    m, runner, store = setup
    rt = FusedRuntime()
    import witt.backends.serving.runtime as runtime_module

    def broken(*a, **k):
        raise RuntimeError("out of device memory")
    monkeypatch.setattr(runtime_module, "build_plan", broken)
    b = new_bundle()
    wid = bundle_rid(b, 0)
    store.put_bundle(b, {wid: WireProgram(reads=read_all(3))})
    rt.attach(runner)
    assert rt.begin_forward([wid], [(0, 0, 3)]) is None
    (mf,) = rt.finish_many([(wid, 3)])
    assert "planning this forward failed" in mf["error"] and "out of device memory" in mf["error"]


# -- a forward that only reads ends after the last layer it needs ---------------------------

@pytest.fixture
def ran(setup):
    """The decoder layers whose computation ran, in order."""
    log = []
    for i, layer in enumerate(setup[0].model.layers):
        layer.mlp.register_forward_hook(lambda *_, i=i: log.append(i))
    return log


def test_a_forward_that_only_reads_stops_after_the_last_layer_it_needs(setup, ran):
    """Every site, read alone: the same numbers, bit for bit, as in a whole
    forward, from the layers up to the one that reaches the site."""
    m, runner, store = setup
    rt, ids = FusedRuntime(), torch.tensor([3, 1, 4, 1, 5])
    (whole,) = run(runner, store, rt, [(ids, WireProgram(reads=read_all(5)))])
    assert ran == [0, 1, 2]
    for site in SITES:
        module, l = site.split(".")
        del ran[:]
        read = WireRead(site, int(l), module, Positions.range(0, 5))
        (got,) = run(runner, store, rt, [(ids, WireProgram(reads=[read], output=False))])
        assert torch.equal(got[site], whole[site]), site
        assert ran == list(range(min(rt.available[int(l), module], L - 1) + 1)), site
    assert rt.available[0, "attn_out"] == 0 and rt.available[0, "resid_post"] == 1     # the next norm completes it


def test_a_forward_is_as_deep_as_its_deepest_request(setup, ran):
    m, runner, store = setup
    rt, a, b = FusedRuntime(), torch.tensor([3, 1, 4]), torch.tensor([9, 2])

    def reads(module, output=False):
        return WireProgram(reads=[WireRead("h", 0, module, Positions.range(0, 2))], output=output)
    shallow = run(runner, store, rt, [(a, reads("attn_out")), (b, reads("attn_out"))])
    assert ran == [0]
    del ran[:]
    deeper = run(runner, store, rt, [(a, reads("attn_out")), (b, reads("mlp_out"))])
    assert ran == [0, 1] and torch.equal(deeper[0]["h"], shallow[0]["h"])
    del ran[:]
    whole = run(runner, store, rt, [(a, reads("attn_out")), (b, reads("attn_out", output=True))])
    assert ran == [0, 1, 2] and torch.equal(whole[1]["h"], shallow[1]["h"])     # one of them generates
    # An edit counts as the reads do: it has to be applied where it was planned.
    del ran[:]
    edit = WireOp(1, "attn_out", Positions.range(0, 1), "scale", scale=2.0)
    run(runner, store, rt, [(a, WireProgram(ops=[edit], reads=reads("attn_out").reads, output=False))])
    assert ran == [0, 1]


def test_what_a_forward_stops_after_is_each_requests_whole_program(setup):
    """A prefill in chunks: a chunk nothing is read in still computes the layers
    a later chunk's reads attend through. An ordinary request, a program that
    could not be loaded, or tensor parallelism: the whole model, which with
    nothing to read in this chunk is the engine's own forward."""
    m, runner, store = setup
    rt, bundle = FusedRuntime(), new_bundle()
    wid, other = bundle_rid(bundle, 0), bundle_rid(bundle, 1)
    read = WireProgram(reads=[WireRead("h", 0, "resid_post", Positions.list([6]))], output=False)
    store.put_bundle(bundle, {wid: read, other: read})
    rt.attach(runner)
    assert [rt.begin_forward([wid], [(0, p, 4)]).stop_after for p in (0, 4)] == [1, 1]
    assert rt.begin_forward([wid, None], [(0, 0, 4), (4, 0, 2)]) is None
    assert rt.begin_forward([wid, None], [(0, 4, 4), (4, 0, 2)]).stop_after is None
    assert rt.begin_forward([wid, "witt-lost.0"], [(0, 4, 4), (4, 0, 2)]).stop_after is None
    rt.tp_size = 2
    assert rt.begin_forward([wid], [(0, 4, 4)]).stop_after is None
    assert rt.states[wid].forwards == 6 and rt.states[wid].short_forwards == 2


def test_removing_the_runtime_gives_the_layers_back(setup):
    m, runner, store = setup
    rt = FusedRuntime()
    rt.attach(runner)
    assert all("forward" in vars(layer) for layer in m.model.layers)
    for h in rt._handles:
        h.remove()
    assert not any("forward" in vars(layer) for layer in m.model.layers)
