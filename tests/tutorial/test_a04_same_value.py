"""A04 extension (tutorial/04-wire.md, part 2): one write for the same value.

``witt.resolve.resolve`` collapses the records of a state. Extend it: among the
writes it gives for one site and feature slice, those of one kind (``set``, or
``add``) whose value is THE SAME MEMORY (one tensor, or views of it:
``witt.packing.memory_key``, the test the wire uses to store a tensor once), a
row for all their tokens (``value.dim() == 1``), become one write over all
their tokens, with that tensor as its value (no copy of it). Tokens of such
writes never overlap.

Equal numbers in two different memories do not count: comparing contents would
cost more than it saves. An open-ended range of tokens joins only when the
result is still one range (a list of positions has no open end). Everything
else stays as it is, and the resolved steps still do what the records do, one
by one.
"""
import random

import torch

import witt
from witt.compile import lower, plan
from witt.resolve import resolve
from witt.wire import Positions, WireOp

D, N = 8, 12


def op(kind, positions, value=None, scale=1.0, cols=None):
    return WireOp(3, "resid_post", positions, kind, value=value, scale=scale, cols=cols)


def apply_in_order(ops, x):
    from witt import edits
    x = x.clone()
    for o in ops:
        idx, vrows = o.positions.window(0, x.shape[0])
        if not idx.numel():
            continue
        c0, c1 = o.cols if o.cols is not None else (0, x.shape[1])
        value = o.value if o.value is None or o.value.dim() == 1 else o.value[vrows]
        x[idx, c0:c1] = edits.apply(o.kind, x[idx, c0:c1], value, o.scale)
    return x


def test_the_same_vector_at_two_tokens_is_one_write():
    v = torch.randn(D)
    out = resolve([op("add", Positions.list([5]), v), op("add", Positions.list([1]), v)])
    assert len(out) == 1 and out[0].kind == "add"
    assert out[0].positions == Positions.list([1, 5]) and out[0].value is v      # the tensor itself


def test_equal_numbers_in_different_tensors_do_not_join():
    v = torch.randn(D)
    out = resolve([op("add", Positions.list([5]), v), op("add", Positions.list([1]), v.clone())])
    assert len(out) == 1 and out[0].value.shape == (2, D)        # stacked, a row a token, as before


def test_ranges_of_the_same_value_join():
    v = torch.randn(D)
    out = resolve([op("set", Positions.range(0, 3), v), op("set", Positions.range(6, 9), v)])
    assert len(out) == 1 and out[0].value is v
    assert out[0].positions == Positions.list([0, 1, 2, 6, 7, 8])
    touching = resolve([op("set", Positions.range(0, 3), v), op("set", Positions.range(3, 9), v)])
    assert len(touching) == 1 and touching[0].positions == Positions.range(0, 9)


def test_kinds_and_feature_slices_are_kept_apart():
    v = torch.randn(D)
    assert len(resolve([op("set", Positions.list([1]), v), op("add", Positions.list([5]), v)])) == 2
    h = torch.randn(4)
    out = resolve([op("add", Positions.list([1]), h, cols=(0, 4)), op("add", Positions.list([5]), h, cols=(4, 8))])
    assert len(out) == 2 and {o.cols for o in out} == {(0, 4), (4, 8)}


def test_an_open_end_joins_only_into_one_range():
    v = torch.randn(D)
    apart = resolve([op("add", Positions.range(8, None), v), op("add", Positions.list([2]), v)])
    assert len(apart) == 2                                       # 2 and 8.. are not one range
    joined = resolve([op("add", Positions.range(3, None), v), op("add", Positions.range(0, 3), v)])
    assert len(joined) == 1 and joined[0].positions == Positions.range(0, None) and joined[0].value is v


def test_what_a_hidden_record_cut_apart_comes_back_together():
    """p[:] = A; p[2] = B; p[4:] += C; p[4:] += C; p[2] = A: tokens 0-3 are A again."""
    A, B, C = torch.full((D,), 1.0), torch.full((D,), 2.0), torch.full((D,), 10.0)
    ops = [op("set", Positions.range(0, 10), A), op("set", Positions.list([2]), B),
           op("add", Positions.range(4, 10), C), op("add", Positions.range(4, 10), C),
           op("set", Positions.list([2]), A)]
    out = resolve(ops)
    assert len(out) == 2 and {o.kind for o in out} == {"set"}
    whole = next(o for o in out if o.value is A)
    assert whole.positions == Positions.range(0, 4)
    assert apply_in_order(out, torch.zeros(10, D))[:, 0].tolist() == [1.0] * 4 + [21.0] * 6


def test_resolved_writes_still_do_what_the_records_do():
    for seed in range(300):
        rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
        pool = [torch.randn(D, generator=g) for _ in range(3)]       # few values: many are shared
        ops = []
        for _ in range(rng.randrange(2, 10)):
            kind = rng.choice(["set", "add", "add", "scale"])
            a = rng.randrange(N)
            pos = rng.choice([Positions.list([a]), Positions.range(a, rng.randrange(a + 1, N + 1)),
                              Positions.range(a, None)])
            ops.append(op(kind, pos, scale=rng.choice([0.5, 2.0])) if kind == "scale"
                       else op(kind, pos, rng.choice(pool)))
        x = torch.randn(N, D, generator=g)
        out = resolve(ops)
        assert len(out) <= len(ops), seed
        assert torch.allclose(apply_in_order(out, x), apply_in_order(ops, x), atol=1e-5, rtol=1e-5), seed


def test_in_a_program(fm):
    d = fm.spec.hidden_size
    v = torch.randn(d)
    p = fm.prompt("The Eiffel Tower is in the city of")
    p[1][2].resid_post += v
    p[5][2].resid_post += v
    pl = plan(fm._prompts, [p[-1][3].resid_post._node], [], fm.spec)
    (one,) = lower(pl.states[(p.id, 2, None)], fm._prompts, fm.spec, lambda x, detach=False: x.tensor).ops
    assert one.kind == "add" and one.value.shape == (d,) and one.positions == Positions.list([1, 5])
    q = fm.prompt("The Eiffel Tower is in the city of")
    q[[1, 5]][2].resid_post += v
    a, b = witt.compute(p[-1][3].resid_post, q[-1][3].resid_post)
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)
