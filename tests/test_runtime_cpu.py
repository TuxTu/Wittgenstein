"""The scheduler runtime's hot path, on CPU tensors, against naive references."""
import os
import random

import pytest
import torch

from witt.backends.serving.forward import (DeviceTransform, ForwardCtx, LoadedRead, OpGroup,
                                                 ReadGroup, ReadSlot, RequestState, SiteWork,
                                                 apply_plain, apply_stream, plan_request)
from witt.backends.serving.runtime import Runtime
from witt import edits, lowrank
from witt.transforms import Transform
from conftest import random_sae
from witt.wire import Positions, ranges_index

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


def _group(kind, segs, *, scale=1.0, matrix=None, cols=None, slices=True):
    g = OpGroup(0, kind, cols, scale, matrix, segs=segs)
    g.finalize("cpu")
    if not slices:                        # force the gather/scatter path
        g.use_slices = False
        g.rows = ranges_index([(lo, hi) for lo, hi, _ in segs])
        if kind in ("set", "add"):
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
    segs = [(0, 3, torch.randn(width)), (5, 7, torch.randn(2, width)), (9, 10, torch.randn(width))]
    if kind not in ("set", "add"):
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
    segs = [(1, 4, torch.randn(8)), (6, 8, torch.randn(2, 8))]
    if kind not in ("set", "add"):
        segs = [(lo, hi, None) for lo, hi, _ in segs]
    want = _reference(c + r, kind, segs, 3.0, matrix, None, sae)
    apply_stream(c, r, _group(kind, segs, scale=3.0, matrix=matrix, slices=slices))
    assert torch.allclose(c + r, want, atol=1e-5)
    if kind == "set":                     # exact: contribution holds the target, residual is zero
        for lo, hi, v in segs:
            assert torch.equal((c + r)[lo:hi], torch.broadcast_to(v, (hi - lo, 8)))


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
        s.reads[(0, "resid_post")] = [LoadedRead("r", Positions.range(0, None), None,
                                                 DeviceTransform(Transform.project(arg), (arg,)))]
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
        rg = ReadGroup(None, slots=[ReadSlot(read, "r", 2)], row_ranges=[(0, 2)])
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


class _Ev:
    def synchronize(self):
        pass


def test_assemble_fast_path_and_limit():
    from witt.backends.serving.runtime import _assemble
    ev = _Ev()
    chunks = [([(0, 4)], torch.arange(4.0)[:, None], ev),       # prefill
              ([(4, 5)], torch.tensor([[4.0]]), ev),            # decode steps
              ([(5, 6)], torch.tensor([[5.0]]), ev),
              ([(6, 7)], torch.tensor([[6.0]]), ev)]            # overlap's extra step
    pos, data = _assemble(chunks, limit=6)
    assert pos.tolist() == [0, 1, 2, 3, 4, 5] and data.flatten().tolist() == [0, 1, 2, 3, 4, 5]
    assert data.untyped_storage().nbytes() == data.numel() * data.element_size()  # compact


def test_assemble_keeps_latest_capture_of_a_recomputed_position():
    from witt.backends.serving.runtime import _assemble
    ev = _Ev()
    chunks = [([(0, 3)], torch.tensor([[0.0], [1.0], [2.0]]), ev),
              ([(0, 3)], torch.tensor([[10.0], [11.0], [12.0]]), ev),   # retraction re-prefill
              ([(3, 4)], torch.tensor([[13.0]]), ev)]
    pos, data = _assemble(chunks, limit=10)
    assert pos.tolist() == [0, 1, 2, 3] and data.flatten().tolist() == [10, 11, 12, 13]


def test_store_bundles_and_step_results_round_trip(tmp_path):
    from witt.backends.serving.store import Store, bundle_of, bundle_rid, new_bundle
    from witt.wire import WireProgram, WireRead
    st = Store(tmp_path)
    b = new_bundle()
    progs = {bundle_rid(b, i): WireProgram(reads=[WireRead(f"r{i}", 0, "embed", Positions.list([i]))])
             for i in range(3)}
    st.put_bundle(b, progs)
    back = st.take_bundle(bundle_of(bundle_rid(b, 1)))
    assert set(back) == set(progs) and back[bundle_rid(b, 2)].reads[0].name == "r2"
    assert st.take_bundle(b) is None                              # taken once
    results = {"witt-a.0": {"x": (torch.arange(3), torch.randn(3, 4).bfloat16()),
                            "odd name|with.chars:0": (torch.tensor([7]), torch.randn(1, 2))},
               "witt-a.1": {"y": (torch.arange(2), torch.randn(2, 5))}}
    path = st.put_results("step1", results)
    got = Store.take_results(path)
    assert set(got) == set(results)
    for rid in results:
        for k, (pos, data) in results[rid].items():
            assert torch.equal(got[rid][k][0], pos) and torch.equal(got[rid][k][1], data)
    assert not (tmp_path / "results" / "step1.safetensors").exists()


@pytest.mark.skipif(not os.path.exists("/proc/self/maps"), reason="reads /proc/self/maps")
def test_a_kept_result_does_not_hold_the_results_file(tmp_path):
    """One request's vectors, kept, must not hold the memory of every request
    that shared the file: the store's size limit counts the vectors alone."""
    from witt.backends.serving.store import Store
    results = {f"witt-b.{i}": {"x": (torch.arange(64), torch.randn(64, 256))} for i in range(8)}
    path = Store(tmp_path).put_results("held", results)
    kept = Store.take_results(path)["witt-b.3"]["x"]
    assert path not in open("/proc/self/maps").read()              # nothing maps the removed file
    assert torch.equal(kept[1], results["witt-b.3"]["x"][1]) and torch.equal(kept[0], torch.arange(64))


def test_inline_results_round_trip_through_pickle():
    import pickle
    from witt.backends.serving.store import from_inline, to_inline
    for t in (torch.randn(3, 4).bfloat16(), torch.arange(5), torch.empty(0), torch.randn(2, 0).bfloat16(),
              torch.tensor(1.5), torch.randn(4, 2)[:, 1], torch.randn(2, 3).half()):
        u = from_inline(pickle.loads(pickle.dumps(to_inline(t))))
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
    from witt.backends.serving.client import LiveReader
    from witt.backends.serving.store import Store
    from witt.wire import TOKENS
    rt = Runtime()
    rt.device, rt.dtype, rt.store = "cpu", torch.float32, Store(tmp_path)
    for rid, live in (("witt-x.0", True), ("witt-x.1", False)):
        s = RequestState(rid)
        s.reads[(0, "attn_z")] = [LoadedRead("r", Positions.range(0, None), None)]
        s.read_names, s.chunks = ["r"], {"r": []}
        if live:
            s.live.add("r")
        rt.states[rid] = s
    got = []
    for step, (layout, ids) in enumerate([([(0, 0, 3), (3, 0, 2)], [11, 12, 13, 21, 22]),
                                          ([(0, 3, 1), (1, 2, 1)], [14, 23])]):
        ctx = rt.begin_forward(["witt-x.0", "witt-x.1"], layout, torch.tensor(ids))
        x = torch.arange(ctx.rows * 4, dtype=torch.float32).view(ctx.rows, 4) + 100 * step
        rt.plain_site(ctx, (0, "attn_z"), x)
        rt.end_forward(ctx)
        rt.live.drain()
        with LiveReader(rt.store, ["witt-x.0", "witt-x.1"], lambda i, rows: got.append((i, rows))):
            pass
    assert [i for i, _ in got] == [0, 0]                   # one delivery per forward, live only
    (_, first), (_, second) = got
    assert first[TOKENS][0].tolist() == [0, 1, 2] and first[TOKENS][1].tolist() == [11, 12, 13]
    assert first["r"][0].tolist() == [0, 1, 2] and torch.equal(first["r"][1], torch.arange(12.0).view(3, 4))
    assert second[TOKENS][1].tolist() == [14] and second["r"][0].tolist() == [3]
    manifests = rt.finish_many([("witt-x.0", 4), ("witt-x.1", 3)])
    assert all(m_["error"] is None for m_ in manifests)
    assert not list((tmp_path / "events").iterdir())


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
