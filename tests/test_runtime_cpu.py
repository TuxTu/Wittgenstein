"""The scheduler runtime's hot path, on CPU tensors, against naive references."""
import gc
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from witt import edits, lowrank
from witt.backends.base import BackendRequest
from witt.backends.serving import runtime
from witt.backends.serving import store as serving_store
from witt.backends.serving.client import _Growing
from witt.backends.serving.forward import (DeviceTransform, ForwardCtx, LoadedOp, LoadedRead, OpGroup,
                                           ReadGroup, ReadSlot, RequestState, SiteWork, Steady,
                                           apply_plain, apply_stream, plan_request)
from witt.backends.serving.runtime import Runtime, _collect, _Copied
from witt.backends.serving.store import Rows, Store, bundle_of, bundle_rid, joined, new_bundle
from witt.transforms import Transform
from witt.wire import FAR, Positions, WireProgram, WireRead, ranges_index
from conftest import arrivals, random_sae, taken

#: Every kind that edits rows, from the one definition: a kind added to
#: witt.edits is tested here, and fails until _reference has its formula.
KINDS = [k for k, v in edits.KIND.items() if v.value in ("rows", "none") or v.dependent]
FEATURES, ARG = [0, 3, 5], 2.0


@pytest.mark.parametrize("spec", [Positions.range(3, 11), Positions.range(5, None),
                                  Positions.list([9, 2, 3, 4, 15, 7])])
def test_segments_match_brute_force(spec):
    if spec.is_explicit:
        every = [(p, i) for i, p in enumerate(spec.items.tolist())]
    else:
        every = [(p, p - spec.start) for p in range(spec.start, spec.stop or 100)]
    for pos0, n in [(0, 20), (0, 4), (4, 4), (8, 1), (14, 3), (30, 2)]:
        got = []
        for lo, hi, v0 in spec.segments(pos0, n):
            got += [(pos0 + l, v0 + (l - lo)) for l in range(lo, hi)]
        assert got == sorted((p, i) for p, i in every if pos0 <= p < pos0 + n), (spec, pos0, n)
        off, vidx = spec.window(pos0, n)
        assert list(zip((off + pos0).tolist(), vidx.tolist())) == got


@pytest.mark.parametrize("spec", [Positions.range(3, 11), Positions.range(5, None), Positions.range(4, 4),
                                  Positions.list([9, 2, 3, 4, 15, 7])])
def test_same_until_matches_brute_force(spec):
    inside = [bool(spec.segments(p, 1)) for p in range(40)]
    for p in range(20):
        later = [q for q in range(p + 1, 40) if inside[q] != inside[p]]
        assert spec.same_until(p) == (later[0] if later else FAR), (spec, p)


def test_ranges_index_concatenates_ranges():
    assert ranges_index([(3, 6)]).tolist() == [3, 4, 5]
    assert ranges_index([(0, 2), (7, 8), (4, 7)]).tolist() == [0, 1, 7, 4, 5, 6]


def _matrix(kind, width, seed):
    """The op's matrix (project_out basis, SAE editor, low-rank pack) and what the
    reference needs to apply it by definition (the SAE, or (A, b, B))."""
    g = torch.Generator().manual_seed(seed)
    if kind == "project_out":
        return torch.linalg.qr(torch.randn(width, 2, generator=g))[0].T.contiguous(), None
    if kind.startswith("feature"):
        sae = random_sae(width, g, width=8)
        return sae.editor(FEATURES, ARG), sae
    if kind == "lowrank":
        a, b, B = torch.randn(width, 2, generator=g), torch.randn(2, generator=g), torch.randn(2, width, generator=g)
        return lowrank.pack(a, b, B), (a, b, B)
    if kind == "clamp":                   # rows [u | lo | hi], u orthonormal
        u = torch.linalg.qr(torch.randn(width, 2, generator=g))[0].T
        return torch.cat([u, torch.tensor([[-0.3], [0.1]]), torch.tensor([[0.2], [0.4]])], 1), None
    if kind == "add_normed":              # (1, d): coef · v / ‖v‖
        v = torch.randn(1, width, generator=g)
        return 0.7 * v / v.norm(), None
    if kind == "route":                   # (1, E + 1): +1 on, -1 off, then ε
        code = torch.zeros(1, width + 1)
        code[0, 0], code[0, 2], code[0, -1] = 1.0, -1.0, 0.05
        return code, None
    return None, None


def _row(kind, *shape):
    """A value for this kind: of ``put``, some of the features only."""
    v = torch.randn(*shape)
    return v.masked_fill(v > 0.2, float("nan")) if kind == "put" else v


def _group(kind, segs, *, scale=1.0, matrix=None, cols=None, slices=True):
    g = OpGroup(0, kind, cols, scale, matrix, segs=segs)
    g.finalize("cpu")
    if not slices:                        # force the gather/scatter path
        g.use_slices = False
        g.rows = ranges_index([(lo, hi) for lo, hi, _ in segs])
        if kind in edits.ROW_VALUED:
            g.values = torch.cat([v.expand(hi - lo, -1) if v.dim() == 1 else v
                                  for lo, hi, v in segs])
    return g


def _reference(x, kind, segs, scale, matrix, cols, extra=None):
    y = x.clone()
    t = y if cols is None else y[:, cols[0]:cols[1]]
    for lo, hi, v in segs:
        for i, row in enumerate(range(lo, hi)):
            vi = None if v is None else (v if v.dim() == 1 else v[i])
            if kind == "set":
                t[row] = vi
            elif kind == "add":
                t[row] = t[row] + vi
            elif kind == "scale":
                t[row] = t[row] * scale
            elif kind == "mul":
                t[row] = t[row] * vi
            elif kind == "put":           # the features that have a number, one at a time
                for j, number in enumerate(vi.tolist()):
                    if not math.isnan(number):
                        t[row, j] = number
            elif kind == "project_out":
                s = t[row].float()
                t[row] = s - (s @ matrix.T) @ matrix
            elif kind == "lowrank":
                a, b, B = extra
                t[row] = t[row] + (t[row] @ a + b) @ B
            elif kind.startswith("feature"):   # the definition, from the full encoding
                f = extra.encode(t[row][None])[0, FEATURES]
                new = torch.full_like(f, ARG) if kind == "feature_set" else f * ARG
                t[row] = t[row] + (new - f) @ extra.W_dec[FEATURES]
            elif kind == "clamp":         # each direction's projection bounded, one at a time
                w = t.shape[1]
                for u, lo, hi in zip(matrix[:, :w], matrix[:, w], matrix[:, w + 1]):
                    proj = float(t[row] @ u)
                    t[row] = t[row] + (min(max(proj, float(lo)), float(hi)) - proj) * u
            elif kind == "add_normed":
                t[row] = t[row] + t[row].norm() * matrix[0]
            elif kind == "route":         # expert 0 on (max + ε), expert 2 off (min − ε)
                x0, eps = t[row].clone(), float(matrix[0, -1])
                t[row, 0], t[row, 2] = x0.max() + eps, x0.min() - eps
            else:
                raise AssertionError(f"no reference formula for {kind}: add one")
    return y


@pytest.mark.parametrize("slices", [True, False])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("cols", [None, (2, 6)])
def test_plain_kernels_match_reference(kind, cols, slices):
    torch.manual_seed(0)
    x = torch.randn(12, 8)
    width = 8 if cols is None else cols[1] - cols[0]
    matrix, sae = _matrix(kind, width, 0)
    segs = [(0, 3, _row(kind, width)), (5, 7, _row(kind, 2, width)), (9, 10, _row(kind, width))]
    if kind not in edits.ROW_VALUED:
        segs = [(lo, hi, None) for lo, hi, _ in segs]
    want = _reference(x, kind, segs, 0.5, matrix, cols, sae)
    apply_plain(x, _group(kind, segs, scale=0.5, matrix=matrix, cols=cols, slices=slices))
    assert torch.allclose(x, want, atol=1e-5)


@pytest.mark.parametrize("slices", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_stream_kernels_edit_the_sum(kind, slices):
    torch.manual_seed(1)
    c, r = torch.randn(10, 8), torch.randn(10, 8)
    matrix, sae = _matrix(kind, 8, 1)
    segs = [(1, 4, _row(kind, 8)), (6, 8, _row(kind, 2, 8))]
    if kind not in edits.ROW_VALUED:
        segs = [(lo, hi, None) for lo, hi, _ in segs]
    want = _reference(c + r, kind, segs, 3.0, matrix, None, sae)
    apply_stream(c, r, _group(kind, segs, scale=3.0, matrix=matrix, slices=slices))
    assert torch.allclose(c + r, want, atol=1e-5)
    if kind in ("set", "put"):            # exact: contribution holds the target, residual is zero
        for lo, hi, v in segs:
            v = torch.broadcast_to(v, (hi - lo, 8))
            assert torch.equal((c + r)[lo:hi][~v.isnan()], v[~v.isnan()])


@pytest.mark.parametrize("slices", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_put_leaves_the_other_features_bit_for_bit(slices, dtype):
    """What it does not name is not even rounded, and may be infinite (a banned expert)."""
    c, r = torch.randn(4, 6, dtype=dtype), torch.randn(4, 6, dtype=dtype)
    c[1, 0] = -math.inf
    v = torch.tensor([math.nan, 0.5, math.nan, -math.inf, 0.0, math.nan], dtype=dtype)
    x, c0, r0, named = c.clone(), c.clone(), r.clone(), ~v.isnan()
    apply_plain(x, _group("put", [(1, 3, v)], slices=slices))
    apply_stream(c, r, _group("put", [(1, 3, v)], slices=slices))
    for got, was in ((x, c0), (c, c0), (r, r0)):
        assert torch.equal(got[:, ~named], was[:, ~named]) and torch.equal(got[[0, 3]], was[[0, 3]])
    assert torch.equal(x[1:3, named], v[named].expand(2, -1)) and torch.equal((c + r)[1:3, named], x[1:3, named])


def test_random_layouts_agree_between_paths():
    rnd = random.Random(0)
    for _ in range(50):
        x = torch.randn(40, 6)
        segs, row = [], 0
        while row < 38:
            lo = row + rnd.randint(0, 2)
            hi = min(40, lo + rnd.randint(1, 4))
            segs.append((lo, hi, torch.randn(6) if rnd.random() < 0.5 else torch.randn(hi - lo, 6)))
            row = hi
        a, b = x.clone(), x.clone()
        apply_plain(a, _group("add", segs, slices=True))
        apply_plain(b, _group("add", segs, slices=False))
        assert torch.allclose(a, b, atol=1e-6)


def test_requests_sharing_a_transform_argument_share_one_read_group():
    """One gather and one transform per site for a batch reading the same basis."""
    basis = torch.randn(2, 8)

    def request(rid, arg):
        s = RequestState(rid)
        s.reads.append(LoadedRead("r", 0, "resid_post", Positions.range(0, None),
                                  transform=DeviceTransform(Transform.project(arg), (arg,))))
        return s

    specs = {}
    plan_request(request("a", basis), 0, 0, 4, {}, specs)
    plan_request(request("b", basis), 4, 0, 3, {}, specs)
    assert len(specs) == 1 and len(next(iter(specs.values()))) == 2
    plan_request(request("c", basis.clone()), 7, 0, 2, {}, specs)    # equal values, not shared
    assert len(specs) == 2


def _work(edit=None, read=None):
    """Site work: an add of ones on rows [0, 2) for request `edit`, a read of
    rows [0, 2) for request `read`."""
    w = SiteWork()
    if edit is not None:
        g = OpGroup(0, "add", None, 1.0, None, members=[edit], segs=[(0, 2, torch.ones(4))])
        g.finalize("cpu")
        w.groups.append(g)
    if read is not None:
        r = LoadedRead("r", 1, "attn_z", Positions.range(0, 2))
        rg = ReadGroup(None, slots=[ReadSlot(read, r, 2)], row_ranges=[(0, 2)])
        rg.finalize("cpu")
        w.read_groups.append(rg)
    return w


def test_planned_work_that_never_runs_fails_its_request():
    """An inactive hook (SGLang only logs one it cannot apply), or a model path
    that bypasses one, must fail the request, not silently skip its work."""
    a, b, c = RequestState("witt-a"), RequestState("witt-b"), RequestState("witt-c")
    ctx = ForwardCtx(sites={(0, "attn_z"): _work(edit=a), (1, "attn_z"): _work(read=b),
                            (2, "attn_z"): _work(edit=c)}, states=[a, b, c], rows=2)
    rt = Runtime()
    rt.plain_site(ctx, (2, "attn_z"), torch.zeros(2, 4))
    rt.end_forward(ctx)
    assert "not reached" in a.error and "not reached" in b.error and c.error is None


def test_site_runs_once_and_only_on_the_full_batch():
    a, b = RequestState("witt-a"), RequestState("witt-b")
    ctx = ForwardCtx(sites={(0, "attn_z"): _work(edit=a), (1, "attn_z"): _work(edit=b)},
                     states=[a, b], rows=4)
    rt = Runtime()
    part = torch.zeros(2, 4)                    # e.g. a micro-batch: fewer rows than planned
    rt.plain_site(ctx, (0, "attn_z"), part)
    assert "2 rows" in a.error and not part.any()
    x = torch.zeros(4, 4)
    rt.plain_site(ctx, (1, "attn_z"), x)
    rt.plain_site(ctx, (1, "attn_z"), x)        # a second visit is refused, not applied again
    assert "twice" in b.error and torch.equal(x[:2], torch.ones(2, 4))


@pytest.mark.parametrize("at_least, runs", [(256, [9]), (6, [6, 3]), (1, [3, 3, 3])])
def test_a_transform_runs_once_for_many_layers(at_least, runs, monkeypatch, tmp_path):
    """A few rows cost it as much as many: those of several layers wait for each
    other, and each still reaches its own request, read and layer."""
    monkeypatch.setattr("witt.backends.serving.runtime.TOGETHER", at_least)
    rt, basis, states = Runtime(), torch.randn(2, WIDTH), [RequestState("witt-r.0"), RequestState("witt-r.1")]
    rt.spec, rt.device, rt.store = type("Spec", (), {"n_layers": LAYERS}), "cpu", Store(tmp_path)
    project = DeviceTransform(Transform.project(basis), (basis,))
    for s, tokens in zip(states, ([1], [0, 2])):
        s.reads = [LoadedRead("p", (2, 0, 1), "resid_post", Positions.list(tokens), transform=project),
                   LoadedRead("whole", 1, "resid_post", Positions.list([0]))]
        rt.states[s.rid] = s
    ran, reduce = [], rt._reduce
    monkeypatch.setattr(rt, "_reduce", lambda dt, rows: ran.append(len(rows)) or reduce(dt, rows))
    x = torch.randn(LAYERS, 6, WIDTH)                       # two prompts of three tokens
    ctx = rt.begin_forward([s.rid for s in states], [(0, 0, 3), (3, 0, 3)])
    for l in range(LAYERS):
        rt.plain_site(ctx, (l, "resid_post"), x[l].clone())
    rt.end_forward(ctx)
    assert ran == runs and not ctx.waiting
    got = taken(rt.finish_many([(s.rid, 3) for s in states]))
    order = [2, 0, 1]
    assert torch.allclose(got["witt-r.0"]["p"][1], x[order][:, [1]] @ basis.T)
    assert torch.allclose(got["witt-r.1"]["p"][1], x[order][:, [3, 5]] @ basis.T)
    assert torch.equal(got["witt-r.1"]["whole"][1], x[1, 3:4])


def test_a_transform_that_fails_fails_the_requests_that_read_it(tmp_path):
    rt, basis = Runtime(), torch.randn(2, WIDTH + 1)                                    # one number too wide
    rt.spec, rt.device, rt.store = type("Spec", (), {"n_layers": LAYERS}), "cpu", Store(tmp_path)
    a, b = RequestState("witt-r.0"), RequestState("witt-r.1")
    a.reads = [LoadedRead("p", (0, 1), "resid_post", Positions.list([1]),
                          transform=DeviceTransform(Transform.project(basis), (basis,)))]
    b.reads = [LoadedRead("whole", 1, "resid_post", Positions.list([0]))]
    rt.states.update({s.rid: s for s in (a, b)})
    ctx = rt.begin_forward([a.rid, b.rid], [(0, 0, 3), (3, 0, 3)])
    for l in range(LAYERS):
        rt.plain_site(ctx, (l, "resid_post"), torch.randn(6, WIDTH))
    rt.end_forward(ctx)
    assert "capture failed" in a.error and b.error is None


# -- decode steps alike are planned once ----------------------------------------------------

LAYERS, WIDTH = 3, 6


def _positions(r, P, N):
    """Some positions of a prompt of P tokens and N generated ones, often from or up to the middle."""
    a, b = sorted(r.sample(range(P + N + 1), 2))
    return r.choice([Positions.range(a, b), Positions.range(a, None), Positions.range(P, None),
                     Positions.list(r.sample(range(P + N), 2)), Positions.range(0, None)])


def _served(seed, steady, monkeypatch, folder, apart=False, asks=None, early=None):
    """Requests with random edits and reads come, decode, and go; one is preempted
    and computed anew. Returns what each gets, and how the forwards were planned.
    ``apart``: every layer of a read as a read of its own (``asks``: which they are).
    ``early``: rows go to the client whenever there are this many bytes of them."""
    asks = {} if asks is None else asks
    if early is not None:
        monkeypatch.setattr(runtime, "AHEAD", early)
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    if not steady:
        monkeypatch.setattr(Steady, "possible", staticmethod(lambda layout: False))
    rt = Runtime()
    rt.spec, rt.device, rt.store = type("Spec", (), {"n_layers": LAYERS}), "cpu", Store(folder)
    shared = torch.randn(WIDTH, generator=g)
    reductions = [None, None, *(DeviceTransform(t, tuple(t.tensors())) for t in (
        Transform.project(torch.randn(2, WIDTH, generator=g)), Transform.project(torch.randn(3, WIDTH, generator=g))))]
    asked = []                                          # rid, prompt tokens, new tokens, comes at, states
    for i in range(6):
        P, N, s = r.randint(1, 7), r.randint(15, 40), RequestState(f"witt-t.{i}")
        for l in range(LAYERS):
            for _ in range(r.randint(0, 1)):
                pos, kind = _positions(r, P, N), r.choice(["add", "add", "scale", "set"])
                value = None if kind == "scale" else shared
                if kind != "scale" and (pos.count or 9) < 5:
                    value = torch.randn(pos.count, WIDTH, generator=g)       # its own for every token
                s.ops.setdefault((l, "resid_post"), []).append(LoadedOp(kind, pos, value, 1.5, None))
        for k in range(r.randint(1, 4)):                # each at some layers
            layers, pos = tuple(r.sample(range(LAYERS), r.randint(1, LAYERS))), _positions(r, P, N)
            how = r.choice([(None, dt) for dt in reductions] + [((1, 4), None)])       # columns, transform
            if apart:
                s.reads += [LoadedRead(f"{k}.{l}", l, "resid_post", pos, *how) for l in layers]
            else:
                s.reads.append(LoadedRead(str(k), layers, "resid_post", pos, *how))
            asks.setdefault(s.rid, {})[str(k)] = layers
        if i != 4:                                      # one is an ordinary request
            rt.states[s.rid] = s
        asked.append((s.rid if i != 4 else None, P, N, r.randint(0, 6), torch.randn(LAYERS, P + N, WIDTH, generator=g)))
    back = arrivals(rt.store, {rid: BackendRequest([0] * P, WireProgram(
        reads=[WireRead(rd.name, rd.layer, rd.module, rd.positions) for rd in rt.states[rid].reads]), max_new_tokens=N)
        for rid, P, N, *_ in asked if rid})

    def forward(batch):                                 # [(request, first position, rows)]
        layout, row = [], 0
        for _, p0, n in batch:
            layout.append((row, p0, n))
            row += n
        ctx = rt.begin_forward([asked[i][0] for i, _, _ in batch], layout)
        if ctx is None:
            return
        for l in range(LAYERS):
            x = torch.cat([asked[i][4][l, p0:p0 + n] for i, p0, n in batch])
            rt.plain_site(ctx, (l, "resid_post"), x)
        rt.end_forward(ctx)

    running, got = {}, {}
    for t in range(60):
        come = [i for i, a in enumerate(asked) if a[3] == t]
        if come:
            forward([(i, 0, asked[i][1]) for i in come])
            running.update((i, asked[i][1]) for i in come)
        if t == 9 and running:                          # preempted: what it had is computed anew
            i = next(iter(running))
            forward([(i, 0, running[i])])
        if running:
            forward([(i, p, 1) for i, p in running.items()])      # one more than is needed, as overlap does
            running = {i: p + 1 for i, p in running.items()}
        done = [i for i, p in running.items() if p == asked[i][1] + asked[i][2]]
        ended = rt.finish_many([(asked[i][0], asked[i][1] + asked[i][2] - 1) for i in done if asked[i][0]])
        rt.came_early = getattr(rt, "came_early", 0) + back.poll()
        reads = taken(ended, back)
        got.update((m["rid"], (m["forwards"], reads[m["rid"]])) for m in ended)
        running = {i: p for i, p in running.items() if i not in done}
    assert not running and not rt.states and rt._steady is None
    return got, rt


def _same(one, other):
    assert one.keys() == other.keys() and len(one) == 5
    for rid, (forwards, reads) in one.items():
        assert forwards == other[rid][0] and reads.keys() == other[rid][1].keys()
        for name, (positions, rows) in reads.items():
            assert torch.equal(positions, other[rid][1][name][0]) and torch.equal(rows, other[rid][1][name][1])


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("steady", [True, False])
def test_a_read_of_several_layers_gives_what_a_read_of_each_gives(seed, steady, monkeypatch, tmp_path):
    asks = {}
    together, _ = _served(seed, steady, monkeypatch, tmp_path, asks=asks)
    apart, _ = _served(seed, steady, monkeypatch, tmp_path, apart=True)
    assert any(len(layers) > 1 for reads in asks.values() for layers in reads.values())
    for rid, (forwards, reads) in together.items():
        split = {}
        for k, layers in asks[rid].items():
            positions, rows = reads[k]
            if not positions.numel():                   # it never had a row
                rows = rows.new_empty(len(layers), 0)
            split.update((f"{k}.{l}", (positions, of)) for l, of in zip(layers, rows))
        together[rid] = forwards, split
    _same(together, apart)


@pytest.mark.parametrize("seed", range(12))
def test_a_decode_planned_once_gives_what_planning_every_step_gives(seed, monkeypatch, tmp_path):
    calls = []
    goes_on = Steady.goes_on
    monkeypatch.setattr(Steady, "goes_on", lambda self, *a: calls.append(goes_on(self, *a)) or calls[-1])
    once, _ = _served(seed, True, monkeypatch, tmp_path)
    assert any(calls)
    _same(once, _served(seed, False, monkeypatch, tmp_path)[0])


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("early", [1, 600, 2000])
def test_rows_that_come_while_the_engine_runs_are_those_that_come_at_the_end(seed, early, monkeypatch, tmp_path):
    at_the_end, rt = _served(seed, True, monkeypatch, tmp_path)
    assert rt.came_early == 0
    meanwhile, rt = _served(seed, True, monkeypatch, tmp_path, early=early)
    assert rt.came_early > 0
    _same(meanwhile, at_the_end)


@pytest.mark.parametrize("together", [1, 40, 1 << 18])
def test_a_read_that_comes_in_parts_puts_every_row_in_its_place(together, monkeypatch):
    monkeypatch.setattr(_Growing, "TOGETHER", together)
    request = BackendRequest([0] * 3, WireProgram(reads=[
        WireRead("h", (0, 1), "resid_post", Positions.range(1, None)), WireRead("w", 0, "embed", Positions.list([2, 9])),
        WireRead("none", 0, "embed", Positions.range(7, None))]), max_new_tokens=5)       # positions 0 to 6
    back, some = arrivals(None, {"witt-p.0": request}), torch.arange(48.0).view(2, 12, 2)
    back._take("witt-p.0", {"h": (torch.tensor([1, 2, 3]), some[:, :3])})
    back._take("witt-p.0", {"h": (torch.tensor([2, 3, 4]), some[:, 3:6]),                 # some of it anew
                            "w": (torch.tensor([2]), some[0, :1]), "none": (torch.tensor([7]), some[1, :1])})
    last = {"h": (torch.tensor([5, 6, 7]), some[:, 6:9]), "w": (torch.empty(0, dtype=torch.int64), torch.empty(0)),
            "none": (torch.empty(0, dtype=torch.int64), torch.empty(0))}
    back._files["f"] = {"witt-p.0": last}
    reads = back.result({"rid": "witt-p.0", "path": "f", "computed": 6}, [], {}).result.reads       # it ended early
    positions, rows = reads["h"]
    assert positions.tolist() == [1, 2, 3, 4, 5] and torch.equal(rows, some[:, [0, 3, 4, 5, 6]])
    assert reads["w"][0].tolist() == [2] and torch.equal(reads["w"][1], some[0, :1])
    assert reads["none"][0].numel() == 0


def _through(store, rows):
    """Rows as the client takes them."""
    return store.take(store.put_results("a", rows))


def test_what_was_computed_beyond_the_run_is_left_out(tmp_path):
    s, rows, copied = RequestState("witt-r.0"), Rows(), _Copied()
    chunks = [([(0, 4)], [torch.arange(6.0)[:, None]], [1], [copied]),          # a prefill: rows 1 to 4 are its own
              ([(4, 5)], [torch.tensor([[7.0], [8.0]])], [1], [copied]),        # decode steps
              ([(5, 6)], [torch.tensor([[9.0]])], [0], [copied]),
              ([(6, 7)], [torch.tensor([[10.0]])], [0], [copied])]              # one more, as overlap does
    s.reads = [LoadedRead("h", 0, "embed", Positions.range(0, None), chunks=chunks),
               LoadedRead("never", 0, "embed", Positions.range(50, None))]
    events = _collect(s, 6, rows)
    assert list(events.values()) == [copied]
    reads = _through(Store(tmp_path), rows)["witt-r.0"]
    positions, data = reads["h"]
    assert positions.tolist() == [0, 1, 2, 3, 4, 5] and data.flatten().tolist() == [1, 2, 3, 4, 8, 9]
    assert [t.numel() for t in reads["never"]] == [0, 0]


def test_a_position_computed_again_keeps_its_latest_row():
    blocks = [torch.tensor([[0.0], [1.0], [2.0]]), torch.tensor([[10.0], [11.0], [12.0], [13.0]])]
    positions, rows = joined([[0, [0], [[0, 3]]],                                 # preempted, so it starts over
                              [1, [0], [[0, 3]]], [1, [3], [[3, 4]]]], [b[None] for b in blocks])
    assert positions.tolist() == [0, 1, 2, 3] and rows.tolist() == [[10], [11], [12], [13]]
    block = torch.arange(20.0).view(10, 2)                                        # at two layers: from row 0, and 5
    positions, rows = joined([[0, [0, 5], [[0, 3]]], [0, [1, 6], [[1, 5]]]], [block[None]], True)
    assert positions.tolist() == [0, 1, 2, 3, 4] and rows.shape == (2, 5, 2)
    assert torch.equal(rows, torch.stack([block[[0, 1, 2, 3, 4]], block[[5, 6, 7, 8, 9]]]))


def test_programs_and_rows_travel_through_the_store(tmp_path):
    st = Store(tmp_path)
    b = new_bundle()
    progs = {bundle_rid(b, i): WireProgram(reads=[WireRead(f"r{i}", 0, "embed", Positions.list([i]))])
             for i in range(3)}
    st.put_bundle(b, progs)
    back = st.take_bundle(bundle_of(bundle_rid(b, 1)))
    assert set(back) == set(progs) and back[bundle_rid(b, 2)].reads[0].name == "r2"
    assert st.take_bundle(b) is None                              # taken once

    rows, wide, narrow = Rows(), torch.randn(5, 7).bfloat16(), torch.arange(6).view(3, 2)
    rows.add("witt-a.0", ("x", False), [(0, 2), (4, 5)], [wide], [1])
    rows.add("witt-a.0", ("odd name|with.chars:0", False), [(7, 8)], [narrow], [2])
    rows.add("witt-a.0", ("two layers", True), [(6, 8)], [wide], [3, 0])
    rows.add("witt-a.0", ("one of several", True), [(6, 8)], [wide], [3])
    rows.add("witt-a.1", ("y", False), [(3, 5)], [narrow], [0])
    got = _through(st, rows)
    assert set(got) == {"witt-a.0", "witt-a.1"}
    assert set(got["witt-a.0"]) == {"x", "odd name|with.chars:0", "two layers", "one of several"}
    for (positions, data), at, of in ((got["witt-a.0"]["x"], [0, 1, 4], wide[1:4]),
                                      (got["witt-a.0"]["two layers"], [6, 7], torch.stack([wide[3:], wide[:2]])),
                                      (got["witt-a.0"]["one of several"], [6, 7], wide[None, 3:]),
                                      (got["witt-a.0"]["odd name|with.chars:0"], [7], narrow[2:]),
                                      (got["witt-a.1"]["y"], [3, 4], narrow[:2])):
        assert positions.tolist() == at and data.dtype == of.dtype and torch.equal(data, of)
    assert not list((tmp_path / "results").iterdir())


def test_rows_of_requests_that_still_run_stay_behind(tmp_path):
    """A request that ends sends its rows of a large batch, not the batch."""
    batch, whole = torch.randn(256, 512), torch.randn(4, 512)
    rows = Rows()
    rows.add("witt-a.7", ("ab", True), [(10, 12)], [batch], [200, 3])
    rows.add("witt-a.7", ("c", False), [(0, 3)], [whole], [0])      # most of it: sent as it is
    st = Store(tmp_path)
    path = st.put_results("x", rows)
    assert os.path.getsize(path) < 9 * 512 * 4
    reads = st.take(path)["witt-a.7"]
    assert torch.equal(reads["ab"][1], torch.stack([batch[200:202], batch[3:5]]))
    assert torch.equal(reads["c"][1], whole[:3]) and rows.blocks[1][0] is whole


def test_decode_steps_travel_as_they_were_read(tmp_path):
    """The rows of steps with the same reads are one block, step after step: a
    read takes its row of every one; a request that ends alone sends its own."""
    steps = [torch.randn(8, 512) for _ in range(5)]                 # of four requests, at two layers
    x = torch.stack(steps)
    for mine in ([0, 1, 2, 3], [1]):
        rows = Rows()
        for i in mine:
            rows.add(f"witt-d.{i}", ("two", True), [(10, 15)], steps, [4 + i, i])          # the upper layer first
            rows.add(f"witt-d.{i}", ("one", False), [(10, 12), (20, 22)], steps, [i])      # the last step: beyond its end
        st = Store(tmp_path / f"{len(mine)} requests")
        path = st.put_results("d", rows)
        assert os.path.getsize(path) < (x.nbytes if len(mine) == 4 else 3 * 5 * 512 * 4) + 4096
        for i, got in ((int(rid[-1]), reads) for rid, reads in st.take(path).items()):
            assert got["two"][0].tolist() == [10, 11, 12, 13, 14] and got["one"][0].tolist() == [10, 11, 20, 21]
            assert torch.equal(got["two"][1], torch.stack([x[:, 4 + i], x[:, i]]))
            assert torch.equal(got["one"][1], x[:4, i])


def _of_eight(batch):
    rows = Rows()
    for i in range(8):
        rows.add(f"witt-b.{i}", ("x", False), [(0, len(batch) // 8)], [batch], [len(batch) // 8 * i])
        rows.add(f"witt-b.{i}", ("two", True), [(0, 2)], [batch], [i, i + 8])
    return rows


@pytest.mark.skipif(not os.path.exists("/proc/self/maps"), reason="reads /proc/self/maps")
@pytest.mark.parametrize("keep", [0, 1 << 20])
def test_a_kept_result_does_not_hold_the_results_file(keep, monkeypatch, tmp_path):
    """One request's vectors, kept, must not hold the memory of every request
    that shared the file: the store's size limit counts the vectors alone. A file
    given back is written again, and what was taken from it stays as it was."""
    monkeypatch.setattr(serving_store, "KEEP", keep)
    st, batch = Store(tmp_path), torch.randn(8 * 64, 256)
    path = st.put_results("held", _of_eight(batch))
    file = os.stat(path).st_ino
    first = st.take(path)["witt-b.3"]
    assert not list((tmp_path / "results").iterdir()) and len(list((tmp_path / "free").iterdir())) == (keep > 0)
    assert (str(tmp_path) in open("/proc/self/maps").read()) == (keep > 0)
    path = st.put_events("next", _of_eight(-batch))
    assert (os.stat(path).st_ino == file) or keep == 0
    second = st.take(path)["witt-b.3"]
    for got, x in ((first, batch), (second, -batch)):
        assert torch.equal(got["x"][1], x[3 * 64:4 * 64]) and got["x"][0].tolist() == list(range(64))
        assert torch.equal(got["two"][1], torch.stack([x[3:5], x[11:13]]))


def test_a_store_goes_with_its_process(tmp_path):
    """At the end of a program that closes nothing; of one that was killed when the
    next starts. Those of processes that run stay."""
    code = ("import os, sys; from witt.backends.serving.store import Store; s = Store.create(sys.argv[1]);"
            "(s.root / 'free' / 'x').write_bytes(b'0' * 99); print(s.root, flush=True); sys.stdin.read(1);"
            "os.kill(os.getpid(), 9) if sys.argv[2] == 'killed' else None")
    start = lambda how: subprocess.Popen([sys.executable, "-c", code, str(tmp_path), how],      # noqa: E731
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    here, runs = Store.create(tmp_path), [start("ends"), start("killed")]
    ends, killed = (Path(p.stdout.readline().strip()) for p in runs)
    assert ends.exists() and killed.exists() and here.root.exists()
    for p in runs:
        p.communicate("x")
    assert not ends.exists() and killed.exists()
    another = Store.create(tmp_path)
    assert not killed.exists() and here.root.exists() and another.root.exists()
    left = here.root
    del here
    gc.collect()
    assert not left.exists() and another.root.exists()
    another.close()


def test_files_are_written_again_whatever_their_sizes(monkeypatch, tmp_path):
    """The smallest that holds the rows, else the largest, which then grows; no more
    than ``KEEP`` bytes are kept; one taken by another thread meanwhile is let go."""
    monkeypatch.setattr(serving_store, "KEEP", 3 << 20)
    st, free, x = Store(tmp_path), tmp_path / "free", torch.arange(1 << 19).view(-1, 64)
    sizes = lambda: sorted(f.stat().st_size for f in free.iterdir())

    def put(n):
        return st.put_results("r", _of_eight(x[:n]))
    for n in (64, 1024, 128, 8000, 256, 8192, 64):
        for i, got in enumerate(st.take(put(n)).values()):
            assert torch.equal(got["x"][1], x[:n][n // 8 * i:n // 8 * (i + 1)])
        assert len(sizes()) <= 1 and set(st._mapped) == {f.name for f in free.iterdir()}
    paths = [put(64), put(512)]                          # both on their way at once
    for path in paths:
        st.take(path)
    kept = sizes()
    assert len(kept) in (1, 2) and sum(kept) <= 3 << 20
    entries = list(os.scandir(free))
    for e, looked_at in zip(entries, (True, False)):
        looked_at and e.stat()                           # its size was read before another thread took it
    names = [f.name for f in free.iterdir()]
    for name in names:
        (free / name).unlink()
    monkeypatch.setattr(os, "scandir", lambda _: entries)
    path = put(64)
    assert path.rsplit(".", 1)[1] not in names and torch.equal(st.take(path)["witt-b.0"]["x"][1], x[:8])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64, torch.bool])
def test_one_element_travels_whatever_its_stride(tmp_path, dtype):
    """torch calls one element contiguous at any stride: 0 for a number broadcast to
    one feature (x[..., 5] = 0.5), the width for one feature of one token."""
    from witt.packing import pack, unpack
    ones = torch.ones(3, 8, dtype=dtype)
    ones[1, 5] = 0
    for t in (ones[0, 0].expand(1), ones[0, 0].expand(1, 1), ones[1:2, 5], ones[:1, 5], ones[1, 5], ones[:, 5],
              ones[1:2, 5:6], ones[0, 0].expand(4), ones.T, ones[:0]):
        back = [unpack(pack({"a": t}))["a"]]
        if t.dim() and len(t):
            rows = Rows()
            rows.add("witt-c.0", ("t", False), [(0, len(t))], [t], [0])
            back.append(_through(Store(tmp_path), rows)["witt-c.0"]["t"][1])
        for u in back:
            assert u.dtype == t.dtype and u.shape == t.shape and torch.equal(u, t)


def test_equal_index_arguments_share_one_device_tensor():
    """Every request builds its own token-id tensor for logprob / gather; equal ones
    are uploaded once, so their reads fall into one read group."""
    from witt.wire import WireProgram, WireRead
    rt = Runtime()
    rt.device, rt.dtype = "cpu", torch.float32

    def prog(toks):
        return WireProgram(reads=[WireRead("m", 0, "resid_post", Positions.list([0]),
                                           transform=Transform.gather(toks))])

    programs = {"a": prog([11, 12]), "b": prog([11, 12]), "c": prog([11, 13])}
    up = rt._upload(programs)
    arg = {rid: programs[rid].reads[0].transform.arg for rid in programs}
    dev = {rid: up[rid][1][id(arg[rid])] for rid in programs}
    assert dev["a"] is dev["b"] and dev["a"] is not dev["c"]
    assert dev["c"].tolist() == [11, 13]


def test_live_rows_leave_after_each_forward_with_their_tokens(tmp_path):
    """A live read's rows go to the store when its forward ends, with the input
    token at each of their positions; the client's reader hands them over by
    request. A read that is not live waits for the request's end."""
    from witt.wire import TOKENS
    rt = Runtime()
    rt.device, rt.dtype, rt.store = "cpu", torch.float32, Store(tmp_path)
    asked = {}
    for rid, live in (("witt-x.0", True), ("witt-x.1", False)):
        s = RequestState(rid)
        s.reads.append(LoadedRead("r", 0, "attn_z", Positions.range(0, None), live=live))
        rt.states[rid] = s
        asked[rid] = BackendRequest([0, 0, 0], WireProgram(reads=[
            WireRead("r", 0, "attn_z", Positions.range(0, None), live=live)]), max_new_tokens=2)
    got = []
    back = arrivals(rt.store, asked, lambda i, rows: got.append((i, rows)))
    for step, (layout, ids) in enumerate([([(0, 0, 3), (3, 0, 2)], [11, 12, 13, 21, 22]),
                                          ([(0, 3, 1), (1, 2, 1)], [14, 23])]):
        ctx = rt.begin_forward(["witt-x.0", "witt-x.1"], layout)
        rt.take_tokens(ctx, torch.tensor(ids))
        x = torch.arange(ctx.rows * 4, dtype=torch.float32).view(ctx.rows, 4) + 100 * step
        rt.plain_site(ctx, (0, "attn_z"), x)
        rt.end_forward(ctx)
        rt.sender.drain()
        back.poll()
    assert [i for i, _ in got] == [0, 0]                   # one delivery per forward, live only
    (_, first), (_, second) = got
    assert first[TOKENS][0].tolist() == [0, 1, 2] and first[TOKENS][1].tolist() == [11, 12, 13]
    assert first["r"][0].tolist() == [0, 1, 2] and torch.equal(first["r"][1], torch.arange(12.0).view(3, 4))
    assert second[TOKENS][1].tolist() == [14] and second["r"][0].tolist() == [3]
    manifests = rt.finish_many([("witt-x.0", 4), ("witt-x.1", 3)])
    assert all(m_["error"] is None for m_ in manifests)
    assert not list((tmp_path / "events").iterdir())
    whole = taken(manifests, back)                         # the result has the live ones too
    assert torch.equal(whole["witt-x.0"]["r"][1], torch.cat([first["r"][1], second["r"][1]]))
    assert whole["witt-x.1"]["r"][0].tolist() == [0, 1, 2]


def test_live_reads_take_no_gradient_or_next_token_logprob():
    from witt.core.sites import ModelSpec
    from witt.errors import WireError
    from witt.wire import WireProgram, WireRead, validate
    spec = ModelSpec(name="t", n_layers=2, hidden_size=8, n_heads=2, head_dim=4,
                     intermediate_size=16, vocab_size=32)
    ok = WireRead("a", 1, "logits", Positions.range(0, None), transform=Transform.topk(2), live=True)
    validate(WireProgram(reads=[ok]), spec)
    for bad in (WireRead("b", 0, "resid_post", Positions.range(0, None), grad=True, live=True),
                WireRead("c", 1, "logits", Positions.range(0, None),
                         transform=Transform.next_logprob(), live=True)):
        with pytest.raises(WireError, match="live"):
            validate(WireProgram(reads=[bad]), spec)
