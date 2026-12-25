"""The trace of a state, collapsed (witt/resolve.py): the resolved ops do what
the records do when applied one by one, in order; each state is resolved from
its own records, so a reference to an earlier state is not affected; a read
that a ``set`` decides is known without the model."""
import math
import random

import pytest
import torch

from witt import edits
from witt.resolve import decided, resolve
from witt.wire import Positions, WireOp

D, N = 8, 12                                       # features, tokens (an open-ended range runs to N)
NAN = math.nan                                     # in a ``put``: this feature is left alone


def apply_in_order(ops, x: torch.Tensor, site=(3, "resid_post")) -> torch.Tensor:
    """The plain method: every op of a site, one by one, in the order given."""
    x = x.clone()
    for o in ops:
        if (o.layer, o.module) != site:
            continue
        idx, vrows = o.positions.window(0, x.shape[0])
        if not idx.numel():
            continue
        c0, c1 = o.cols if o.cols is not None else (0, x.shape[1])
        value = o.value if o.value is None or o.value.dim() == 1 or o.kind not in edits.ROW_VALUED \
            else o.value[vrows]
        x[idx, c0:c1] = edits.apply(o.kind, x[idx, c0:c1], value, o.scale)
    return x


def op(kind, positions, value=None, scale=1.0, cols=None, site=(3, "resid_post")):
    return WireOp(site[0], site[1], positions, kind, value=value, scale=scale, cols=cols)


def rng_positions(rng):
    kind = rng.choice(["range", "range", "open", "list", "one"])
    if kind == "range":
        a = rng.randrange(N)
        return Positions.range(a, rng.randrange(a + 1, N + 1))
    if kind == "open":
        return Positions.range(rng.randrange(N), None)
    if kind == "one":
        return Positions.list([rng.randrange(N)])
    return Positions.list(rng.sample(range(N), rng.randrange(1, 6)))


KINDS = ("set", "put", "add", "scale", "mul", "project_out")


def rng_op(rng, g, kinds=KINDS, sliced=True):
    kind, pos = rng.choice(kinds), rng_positions(rng)
    cols = (2, 6) if sliced and rng.random() < 0.15 else None
    width = D if cols is None else cols[1] - cols[0]
    if kind == "scale":
        return op(kind, pos, scale=rng.choice([0.5, -1.0, 2.0, 0.0, 3.0]), cols=cols)
    if kind == "project_out":
        basis = torch.linalg.qr(torch.randn(width, 2, generator=g)).Q.T.contiguous()
        return op(kind, pos, basis, cols=cols)
    count = pos.count
    per_token = count is not None and rng.random() < 0.5
    value = torch.randn(count, width, generator=g) if per_token else torch.randn(width, generator=g)
    if kind == "put":                                # some of the features, the same or not at each token
        value = value.masked_fill(torch.rand(value.shape if rng.random() < 0.5 else width, generator=g) < 0.6, NAN)
    return op(kind, pos, value, cols=cols)


# -- the resolved ops do what the records do, one by one -----------------------------------

@pytest.mark.parametrize("seed", range(300))
def test_resolved_ops_equal_the_records_applied_in_order(seed):
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    ops = [rng_op(rng, g) for _ in range(rng.randrange(2, 12))]
    x = torch.randn(N, D, generator=g)
    want, got = apply_in_order(ops, x), apply_in_order(resolve(ops), x)
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-5), (seed, ops)


@pytest.mark.parametrize("seed", range(100))
def test_hiding_behind_a_set_is_exact(seed):
    """With ``set`` alone nothing is recomputed: the result is bit for bit."""
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    ops = [rng_op(rng, g, kinds=("set",), sliced=False) for _ in range(rng.randrange(2, 10))]
    x = torch.randn(N, D, generator=g)
    assert torch.equal(apply_in_order(resolve(ops), x), apply_in_order(ops, x))


@pytest.mark.parametrize("seed", range(60))
def test_every_earlier_state_resolves_from_its_own_records(seed):
    """A reference made after k records reads the state of the first k. Each
    state is resolved alone, so the records after it (and what they hide or
    absorb) cannot change it: resolve(first k) is the first k applied in order,
    for every k."""
    rng, g = random.Random(1000 + seed), torch.Generator().manual_seed(seed)
    ops = [rng_op(rng, g) for _ in range(10)]
    x = torch.randn(N, D, generator=g)
    for k in range(len(ops) + 1):
        want = apply_in_order(ops[:k], x)
        assert torch.allclose(apply_in_order(resolve(ops[:k]), x), want, atol=1e-5, rtol=1e-5), (seed, k)
    assert len(ops) == 10                            # the records themselves are never touched


@pytest.mark.parametrize("seed", range(100))
def test_features_set_to_infinity_stay_so(seed):
    """Banned experts: −∞ at some features, again at others, more edits before and
    after. No step makes a 0·∞ that the records do not make."""
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    ops = [rng_op(rng, g, kinds=("put", "put", "put", "add", "scale", "mul", "set"), sliced=False)
           for _ in range(rng.randrange(2, 9))]
    for o in ops:
        if o.kind == "put" and rng.random() < 0.7:
            o.value = torch.where(o.value.isnan(), o.value, -math.inf)
    x = torch.randn(N, D, generator=g)
    want, got = apply_in_order(ops, x), apply_in_order(resolve(ops), x)
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-5, equal_nan=True), (seed, ops)


def test_statements_on_some_features_are_one_step():
    """x[..., [0, 2]] = 1; x[..., [2, 5]] = -inf; x[..., 0:1] ...: one ``put``, whatever their number."""
    def put(at, v):
        row = torch.full((D,), NAN)
        row[at] = v
        return op("put", Positions.range(0, N), row)
    ops = [put([0, 2], 1.0), put([2, 5], -math.inf), put([5], 3.0)]
    out = resolve(ops)
    assert len(out) == 1 and out[0].kind == "put"
    x = torch.randn(N, D, generator=torch.Generator().manual_seed(0))
    assert torch.equal(apply_in_order(out, x), apply_in_order(ops, x))
    many = [op("scale", Positions.range(0, N), scale=2.0), op("mul", Positions.range(0, N), torch.arange(float(D))),
            *ops, op("add", Positions.range(0, N), torch.ones(D)), op("scale", Positions.range(0, N), scale=3.0)]
    out = resolve(many)
    assert [o.kind for o in out] == ["mul", "add", "put"]
    assert torch.allclose(apply_in_order(out, x), apply_in_order(many, x), atol=1e-5)


def test_a_set_hides_what_was_recorded_before_it():
    c, b = torch.ones(D), torch.full((D,), 2.0)
    add, put = op("add", Positions.list([2]), c), op("set", Positions.list([2]), b)
    assert resolve([add]) == [add]                   # the state after record 1: add C
    after = resolve([add, put])                      # the state after record 2: set B
    assert [(o.kind, o.positions) for o in after] == [("set", Positions.list([2]))]
    assert torch.equal(after[0].value, b)
    hidden = op("project_out", Positions.range(1, 3), torch.eye(D)[:2])
    whole = op("set", Positions.range(0, 5), b)
    assert resolve([hidden, add, whole]) == [whole]  # another kind of edit is hidden too
    partly = op("set", Positions.range(2, 5), b)
    assert resolve([hidden, partly]) == [hidden, partly]    # token 1 is still projected


def test_a_long_trace_on_one_unit_is_one_step():
    g = torch.Generator().manual_seed(0)
    steps = [op("add", Positions.list([5]), torch.randn(D, generator=g)) for _ in range(1000)]
    out = resolve(steps)
    assert len(out) == 1 and out[0].kind == "add" and out[0].positions.count == 1
    assert torch.allclose(out[0].value.reshape(-1), sum(o.value for o in steps), atol=1e-4)
    mixed = [op("scale", Positions.range(0, N), scale=2.0), *steps[:10],
             op("scale", Positions.range(0, N), scale=0.5)]
    x = torch.randn(N, D, generator=g)
    out = resolve(mixed)
    assert len(out) <= 2                             # 2 x 0.5 = 1: only the adds are left
    assert torch.allclose(apply_in_order(out, x), apply_in_order(mixed, x), atol=1e-5)


def test_the_example_of_the_design_record():
    """p[:][3] = A; p[2][3] = B; p[4:][3] += C  ->  tokens 0, 1, 3: A; 2: B; 4-9: A + C."""
    A, B, C = torch.full((D,), 1.0), torch.full((D,), 2.0), torch.full((D,), 10.0)
    ops = [op("set", Positions.range(0, 10), A), op("set", Positions.list([2]), B),
           op("add", Positions.range(4, 10), C)]
    out = resolve(ops)
    assert out == ops                                # three groups of tokens: no fewer steps than written
    got = apply_in_order(out, torch.full((10, D), float("nan")))[:, 0].tolist()
    assert got == [1.0, 1.0, 2.0, 1.0, 11.0, 11.0, 11.0, 11.0, 11.0, 11.0]   # whatever the model holds
    known = decided(out, 3, "resid_post", Positions.range(0, 10))
    assert known[0].tolist() == list(range(10)) and known[1][:, 0].tolist() == got
    again = [*ops, op("add", Positions.range(4, 10), C), op("set", Positions.list([2]), A)]
    out = resolve(again)                             # five records: tokens 0-3: A; 4-9: A + 2C
    # Tokens 0, 1, 3; token 2; tokens 4-9. (Two writes with the tutorial's A04 extension,
    # which joins the first two: they hold the same tensor.)
    assert len(out) in (2, 3) and {o.kind for o in out} == {"set"}
    assert apply_in_order(out, torch.zeros(10, D))[:, 0].tolist() == [1.0] * 4 + [21.0] * 6


def test_single_token_records_become_one_write():
    g = torch.Generator().manual_seed(1)
    ops = [op("add", Positions.list([t]), torch.randn(D, generator=g)) for t in (7, 2, 5, 3)]
    out = resolve(ops)
    assert len(out) == 1 and out[0].positions == Positions.list([2, 3, 5, 7])
    assert torch.equal(out[0].value[0], ops[1].value) and torch.equal(out[0].value[3], ops[0].value)
    spread = op("add", Positions.range(0, N), torch.ones(D))       # one row for many tokens: not copied
    far = [op("add", Positions.range(0, 3), torch.ones(D)), op("add", Positions.range(6, 9), torch.ones(D))]
    assert resolve([spread]) == [spread] and resolve(far) == far


def test_untouched_when_there_is_nothing_to_resolve():
    a = op("add", Positions.range(0, 4), torch.ones(D))
    b = op("add", Positions.range(0, 4), torch.ones(D), site=(4, "resid_post"))
    ops = [a, b]
    assert resolve(ops) is ops                       # one record a site
    c = op("set", Positions.range(6, 9), torch.ones(3, D))
    out = resolve([a, c])
    assert out[0] is a and out[1] is c               # the same site, no token in common: as written


def test_values_that_require_grad_stay_on_their_graph():
    v, w = torch.ones(D, requires_grad=True), torch.ones(D, requires_grad=True)
    ops = [op("add", Positions.range(0, 4), v), op("scale", Positions.range(0, 4), scale=3.0),
           op("add", Positions.range(2, 6), w)]
    out = apply_in_order(resolve(ops), torch.zeros(N, D)).sum()
    gv, gw = torch.autograd.grad(out, [v, w])
    assert gv.tolist() == [12.0] * D and gw.tolist() == [4.0] * D   # 4 tokens x 3; 4 tokens


# -- reads a set decides ------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(200))
def test_decided_entries_are_what_the_model_would_hold(seed):
    """Run the records on NaN: a unit that comes out a number does not depend
    on the model. ``decided`` names only such units, with those numbers."""
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    ops = [rng_op(rng, g, kinds=("set", *KINDS)) for _ in range(rng.randrange(1, 8))]
    truth = apply_in_order(ops, torch.full((N, D), float("nan")))
    for candidate in (ops, resolve(ops)):
        got = decided(candidate, 3, "resid_post", Positions.range(0, N))
        if got is None:
            continue
        positions, rows = got
        assert not torch.isnan(truth[positions]).any(), (seed, positions)
        assert torch.allclose(rows, truth[positions], atol=1e-5, rtol=1e-5)


def test_decided_names_exactly_the_units_a_set_covers():
    b = torch.arange(3.0)[:, None] * torch.ones(1, D)
    ops = [op("add", Positions.range(0, N), torch.ones(D)),
           op("set", Positions.list([4, 1, 8]), b),             # rows for tokens 4, 1, 8
           op("scale", Positions.range(0, 5), scale=2.0),
           op("project_out", Positions.list([8]), torch.eye(D)[:1])]
    positions, rows = decided(ops, 3, "resid_post", Positions.list([8, 4, 1, 0]))
    assert positions.tolist() == [1, 4] and rows[:, 0].tolist() == [2.0, 0.0]    # 1 x 2, 0 x 2
    assert decided(ops, 3, "resid_post", Positions.range(5, 8)) is None
    assert decided(ops, 2, "resid_post", Positions.range(0, N)) is None          # another site
    assert decided([ops[0], ops[2]], 3, "resid_post", Positions.range(0, N)) is None   # no set at all


# -- in the pipeline: with the collapse and without it, the same numbers ---------------------

import witt                                         # noqa: E402
from conftest import at                             # noqa: E402
from witt.execute import Executor                   # noqa: E402

TEXT = "The Eiffel Tower is in the city of"


def plain(fm, ref, monkeypatch) -> torch.Tensor:
    """A reference's value with every record applied one by one, by a run of
    its own: nothing resolved, nothing decided without the model, nothing kept."""
    with monkeypatch.context() as m:
        m.setattr("witt.compile.resolve", lambda ops: ops)
        m.setattr(Executor, "_decide", lambda self, st, ops, prompts: False)
        m.setattr("witt.compile.State.tokens_needed", lambda self, n, spec: n)      # every token run,
        m.setattr("witt.compile.State.deepest_layer", lambda self, ops: fm.n_layers)     # every edit sent
        return Executor(fm.spec, fm.engine, fm.engine).evaluate(fm._prompts, [ref._node]).values[0]


class Runs:
    """The steps sent with each run of the model: one list of step kinds a state."""

    def __init__(self, fm):
        self.fm, self.sent, self.real = fm, [], fm.executor._request

    def __enter__(self):
        def spy(st, prompts, evaluate, live=frozenset()):
            req = self.real(st, prompts, evaluate, live)
            if req is not None:
                self.sent.append([o.kind for o in req.program.ops])
            return req
        self.fm.executor._request = spy
        return self.sent

    def __exit__(self, *exc):
        self.fm.executor._request = self.real


def test_a_long_trace_is_sent_as_one_step(fm, monkeypatch):
    p, L = fm.prompt(f"{TEXT} (a long trace)"), at(fm.spec, 0.3)
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        p[-1][L].resid_post += 0.01 * torch.randn(fm.d_model, generator=g)
    assert p.version == 200                              # every record is on the prompt
    ref = p[-1][-1].resid_post
    with Runs(fm) as sent:
        got = ref.cpu()
    assert sent == [["add"]]
    assert torch.allclose(got, plain(fm, ref, monkeypatch), atol=1e-4, rtol=1e-4)


def test_a_read_a_set_decides_needs_no_run(fm, monkeypatch):
    p, L = fm.prompt(f"{TEXT} (decided)"), at(fm.spec, 0.5)
    A, B, C = (torch.full((fm.d_model,), x) for x in (1.0, 2.0, 10.0))
    p[:][L].resid_post = A
    h1 = p[2][L].resid_post                              # after record 1
    p[2][L].resid_post = B
    h2 = p[2][L].resid_post                              # after record 2
    p[4:][L].resid_post += C
    with Runs(fm) as sent:
        whole = p[:][L].resid_post.cpu()
        assert whole[:, 0].tolist() == [1.0, 1.0, 2.0, 1.0] + [11.0] * (len(p) - 4)
        assert h1.cpu()[0] == 1.0 and h2.cpu()[0] == 2.0     # each as of the records it saw
        assert sent == []                                # none of it needed the model
        beside = p[:][L].mlp_out.cpu()                   # not the edited tensor: the model runs
        assert len(sent) == 1
    for ref, got in ((p[:][L].resid_post, whole), (p[:][L].mlp_out, beside), (h1, h1.cpu())):
        assert torch.allclose(got, plain(fm, ref, monkeypatch), atol=1e-5)


def test_a_reference_to_an_intermediate_record_is_not_affected(fm, monkeypatch):
    """h is made between two records; the second hides the first in the later
    state's resolution. h still shows the state after the first."""
    p, L = fm.prompt(f"{TEXT} (intermediate)"), at(fm.spec, 0.5)
    C = torch.full((fm.d_model,), 3.0)
    base = p[2][L].resid_post.cpu()
    p[2][L].resid_post += C                              # record 1
    h = p[2][L].resid_post
    down = p[-1][-1].resid_post                          # downstream of record 1
    p[2][L].resid_post = torch.zeros(fm.d_model)         # record 2: a set, hides record 1
    after = p[-1][-1].resid_post
    with Runs(fm) as sent:
        assert torch.allclose(h.cpu(), base + C, atol=1e-5)
        a, b = down.cpu(), after.cpu()
    assert ["add"] in sent and ["set"] in sent           # each state from its own records
    assert not torch.allclose(a, b, atol=1e-3)
    assert torch.allclose(a, plain(fm, down, monkeypatch), atol=1e-5)
    assert torch.allclose(b, plain(fm, after, monkeypatch), atol=1e-5)


@pytest.mark.parametrize("seed", range(8))
def test_the_pipeline_with_and_without_the_collapse(fm, monkeypatch, seed):
    """Random overlapping edits on a few sites (so that traces are long), with
    references made between them. Every reference shows what the records
    applied one by one give."""
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    prompts = [fm.prompt(f"{TEXT}, trace {seed}")]
    n, d = len(prompts[0]), fm.d_model
    layers, refs = [at(fm.spec, 0.3), at(fm.spec, 0.6)], []

    def tokens():
        kind = rng.choice(["one", "run", "list", "all", "open"])
        if kind == "one":
            return rng.randrange(n)
        if kind == "run":
            a = rng.randrange(n)
            return slice(a, rng.randrange(a + 1, n + 1))
        if kind == "list":
            return rng.sample(range(n), rng.randrange(1, 4))
        return slice(None) if kind == "all" else witt.ALL

    for step in range(50):
        p = rng.choice(prompts)
        roll = rng.random()
        if roll < 0.6:
            tk, module = tokens(), rng.choice(["resid_post", "resid_post", "resid_pre", "mlp_out"])
            place = getattr(p[tk][rng.choice(layers)], module)
            op = rng.choice(["add", "add", "scale", "set", "zero", "project", "rows"])
            if op == "add":
                place += torch.randn(d, generator=g)
            elif op == "scale":
                place *= rng.choice([0.5, -1.0, 2.0])
            elif op == "set":
                place.copy_(torch.randn(d, generator=g))
            elif op == "zero":
                place.zero_()
            elif op == "project":
                place.project_out_(torch.randn(d, generator=g))
            elif tk is not witt.ALL and place.dim() == 2:    # a row a token
                place += torch.randn(place.shape[0], d, generator=g)
        elif roll < 0.68 and len(prompts) < 4:
            prompts.append(p.clone())
        else:
            layer = rng.choice([*layers, layers[1] + 1, fm.n_layers - 1])
            refs.append(getattr(p[rng.choice([slice(None), -1, rng.randrange(n)])][layer],
                                rng.choice(["resid_post", "mlp_out", "resid_mid"])))
    assert max(p.version for p in prompts) >= 5              # traces of some length
    for ref in refs:                                     # also those made many records ago
        assert torch.allclose(ref.cpu(), plain(fm, ref, monkeypatch), atol=2e-4, rtol=2e-4), (seed, ref)


def test_a_loop_of_edits_lowers_each_record_once(fm, monkeypatch):
    """Each state builds on the newest one lowered before it: after a read, one
    more edit lowers one record, not the whole trace again. What a state shows
    is still its own records' doing, and a value changed after it was used is
    still reported."""
    import witt.compile as compile_
    p, L, d = fm.prompt(f"{TEXT} (lowered once)"), at(fm.spec, 0.3), fm.d_model
    g = torch.Generator().manual_seed(0)
    values = [0.01 * torch.randn(d, generator=g) for _ in range(40)]
    for v in values[:30]:
        p[-1][L].resid_post += v
    earlier = p[-1][-1].resid_post                       # the state after 30 records
    first = earlier.cpu()
    calls, real = [], compile_._lower_patch

    def counting(patch, *a, **k):
        calls.append(patch)
        return real(patch, *a, **k)

    monkeypatch.setattr(compile_, "_lower_patch", counting)
    for v in values[30:]:
        p[-1][L].resid_post += v
        p[-1][-1].resid_post.cpu()
    assert len(calls) == 10                              # one a new record, not 31 + 32 + ...
    last = p[-1][-1].resid_post
    assert torch.allclose(last.cpu(), plain(fm, last, monkeypatch), atol=1e-4, rtol=1e-4)
    assert torch.equal(earlier.cpu(), first)             # the earlier state is as it was
    old = p.clone()                                      # a clone goes on from what its parent lowered
    assert torch.allclose(old[-1][-1].resid_post.cpu(), last.cpu(), atol=1e-5)
    del calls[:]
    old[-1][L].resid_post -= values[0]
    branch = old[-1][-1].resid_post
    got = branch.cpu()
    assert len(calls) == 1 and torch.allclose(got, plain(fm, branch, monkeypatch), atol=1e-4, rtol=1e-4)
    p[-1][L].resid_post += values[0]
    values[35].add_(1.0)                                 # a value of an earlier record, changed in place
    with pytest.raises(witt.WittError, match="modified in place"):
        p[-1][-1].resid_post.cpu()
