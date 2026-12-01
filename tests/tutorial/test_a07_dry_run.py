"""A07 extension (tutorial/07-executor.md, part 2): a dry run.

``Model.plan(*values) -> witt.compile.Plan`` (and ``witt.plan(*values)``,
which finds the model as ``witt.compute`` does) plans the values exactly as
``compute`` would, with the same prompts, generations and validation, and
runs nothing: no backend is called and nothing is kept. Its ``describe()``
is what ``m.last.plan.describe()`` shows after computing the same values.
"""
import pytest
import torch

import witt
from witt.compile import CompileError, Plan


class Counting:
    def __init__(self, backend):
        self.backend, self.calls = backend, 0
        self.spec = backend.spec

    def execute(self, requests, **kw):
        self.calls += 1
        return self.backend.execute(requests, **kw)


@pytest.fixture
def counted(fm, monkeypatch):
    fwd, grad = Counting(fm.executor.forward), Counting(fm.executor.torch)
    monkeypatch.setattr(fm.executor, "forward", fwd)
    monkeypatch.setattr(fm.executor, "torch", grad)
    return fwd, grad


def test_plan_runs_nothing(fm, counted):
    p = fm.prompt("The Eiffel Tower is in the city of")
    q = fm.prompt("The Colosseum is in the city of")
    p[-1][1].resid_post = q[-1][1].resid_post
    g = p.generate(3)
    values = (p[-1].logits[[1, 2]], g[:][2].resid_post)
    pl = fm.plan(*values)
    assert isinstance(pl, Plan)
    assert sum(b.calls for b in counted) == 0
    assert [len(s) for s in pl.stages] == [1, 1]
    assert witt.plan(*values).describe() == pl.describe()
    witt.compute(*values)
    assert sum(b.calls for b in counted) == 2
    assert fm.last.plan.describe() == pl.describe()


def test_plan_shows_the_torch_backend_for_gradients(fm, counted):
    w = torch.zeros(fm.spec.hidden_size, requires_grad=True)
    p = fm.prompt("The Eiffel Tower is in the city of")
    p[-1][1].resid_post += w
    pl = fm.plan(p[-1][2].resid_post)
    (st,) = pl.states.values()
    assert st.differentiable and "torch/grad" in pl.describe()
    assert sum(b.calls for b in counted) == 0


def test_plan_raises_what_compute_would(fm, counted):
    p = fm.prompt("The Eiffel Tower is in the city of")
    with pytest.raises(CompileError):
        fm.plan(p[len(p) + 2][1].resid_post)         # a token the prompt does not have
    assert sum(b.calls for b in counted) == 0


def test_plan_keeps_nothing(fm, counted):
    p = fm.prompt("The Eiffel Tower is in the city of")
    v = p[1:3][2].resid_post
    fm.plan(v)
    witt.compute(v)
    assert counted[0].calls == 1                      # the dry run answered nothing
