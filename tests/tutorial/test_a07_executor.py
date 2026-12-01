"""A07 (tutorial/07-executor.md), rebuild checks: selecting rows, evaluating
values, reuse and eviction."""
import pytest
import torch

from witt import ir
from witt.execute import Capture, CompileError, Executor, _select, evaluate_value
from witt.wire import Positions


class Counting:
    """A backend that counts its calls."""

    def __init__(self, backend):
        self.backend, self.calls = backend, 0
        self.spec = backend.spec

    def execute(self, requests, **kw):
        self.calls += 1
        return self.backend.execute(requests, **kw)


def _cap():
    return Capture(torch.tensor([2, 3, 4, 5]), torch.arange(4.0)[:, None] * torch.ones(1, 3))


def test_select_by_list_range_and_open_range():
    c = _cap()
    assert _select(c, Positions.list([5, 2]), "x")[:, 0].tolist() == [3.0, 0.0]   # the order asked
    assert _select(c, Positions.range(3, 5), "x")[:, 0].tolist() == [1.0, 2.0]
    assert _select(c, Positions.range(3, None), "x")[:, 0].tolist() == [1.0, 2.0, 3.0]
    assert _select(c, Positions.range(2, 6), "x") is c.rows             # exactly the capture: no copy
    many = Positions.list(list(range(2, 6)) * 1)
    assert _select(c, many, "x").shape == (4, 3)
    with pytest.raises(CompileError, match="not computed"):
        _select(c, Positions.list([1, 2]), "x")
    with pytest.raises(CompileError, match="not computed"):
        _select(c, Positions.range(4, 7), "x")


def test_evaluate_value_runs_each_node_once():
    calls = []

    def f(a, b):
        calls.append(1)
        return a + b

    x = ir.Const(torch.ones(2, requires_grad=True))
    node = ir.Apply(f, (x, x))
    top = ir.Apply(torch.mul, (node, node))
    memo = {}
    out = evaluate_value(top, None, memo)
    assert torch.equal(out, torch.full((2,), 4.0)) and len(calls) == 1 and out.requires_grad
    const = evaluate_value(top, None, memo, detach=True)
    assert not const.requires_grad
    assert evaluate_value(top, None, memo, detach=True) is const       # one tensor per stage
    rd = ir.Read(ir.Region("p", ir.Index(0), ir.Index(0), "resid_post"), 0)
    assert torch.equal(evaluate_value(ir.Apply(torch.neg, (rd,)), lambda r: torch.ones(3)), -torch.ones(3))
    # Values nested in an argument (an index key: a tuple holding a list) are evaluated too.
    key = (slice(None), [ir.Const(torch.tensor(1)), 0])
    picked = evaluate_value(ir.Apply(lambda t, k: t[k[0], [int(k[1][0]), k[1][1]]],
                                     (ir.Const(torch.arange(6.0).reshape(2, 3)), key)), None)
    assert picked.tolist() == [[1.0, 0.0], [4.0, 3.0]]


def test_evaluate_value_has_no_depth_limit():
    """A value accumulated in a loop is one operation per iteration deep."""
    total: ir.Value = ir.Const(torch.zeros(()))
    one = ir.Const(torch.ones(()))
    for _ in range(20_000):
        total = ir.Apply(torch.add, (total, one))
    assert float(evaluate_value(total, None)) == 20_000.0


def test_kept_captures_answer_later_computes(fm):
    eng = Counting(fm.engine)
    ex = Executor(fm.spec, eng, eng)
    p = fm.prompt("The Eiffel Tower is in the city of")
    read = lambda tokens: p[tokens][2].resid_post._node   # noqa: E731
    first = ex.evaluate(fm._prompts, [read(slice(1, 3))]).values[0]
    assert eng.calls == 1
    again = ex.evaluate(fm._prompts, [read(slice(1, 3))]).values[0]
    assert eng.calls == 1 and torch.equal(first, again)               # answered from the cache
    ex.evaluate(fm._prompts, [read(2)])
    assert eng.calls == 1                                             # a subset: still answered
    ex.evaluate(fm._prompts, [read(slice(1, 4))])
    assert eng.calls == 2                                             # position 3 was never kept
    p[1][1].resid_post += 1.0
    ex.evaluate(fm._prompts, [read(2)])
    assert eng.calls == 3                                             # a new version: a new state


def test_eviction_drops_the_least_recently_used(fm):
    d = fm.spec.hidden_size
    eng = Counting(fm.engine)
    one = 3 * d * 4                                                    # 3 fp32 rows
    ex = Executor(fm.spec, eng, eng, cache_bytes=int(one * 1.5))
    a, b = fm.prompt("A B C D E"), fm.prompt("F G H I J")
    ra, rb = a[0:3][1].resid_post._node, b[0:3][1].resid_post._node
    ex.evaluate(fm._prompts, [ra])
    ex.evaluate(fm._prompts, [rb])                                     # over budget: a goes
    assert eng.calls == 2
    ex.evaluate(fm._prompts, [rb])
    assert eng.calls == 2                                              # b stayed
    ex.evaluate(fm._prompts, [ra])
    assert eng.calls == 3                                              # a was evicted
    ex.evaluate(fm._prompts, [ra])
    assert eng.calls == 3
    small = Executor(fm.spec, eng, eng, cache_bytes=1)
    small.evaluate(fm._prompts, [ra])
    small.evaluate(fm._prompts, [ra])
    assert eng.calls == 4                                              # the newest is always kept
