"""A03 (tutorial/03-plan.md), rebuild checks: stages, coverage, differentiability,
ride-along."""
import pytest
import torch

import witt
from witt.compile import CompileError, State, _Coverage, _stages, plan
from witt.ir import Prompt as IRPrompt
from witt.wire import Positions


def _plan(fm, *values, runs=()):
    return plan(fm._prompts, [v._node for v in values], list(runs), fm.spec,
                known_runs=list(fm._runs.values()))


def test_stages_are_topological_levels(fm):
    a, b, c = fm.prompt("A B C D"), fm.prompt("E F G H"), fm.prompt("I J K L")
    b[1][1].resid_post = a[1][1].resid_post          # b@v1 needs a@v0
    c[2][2].resid_post = b[2][2].resid_post          # c@v1 needs b@v1
    pl = _plan(fm, c[0][3].resid_post, a[0][0].resid_post)
    assert [[st.key for st in stage] for stage in pl.stages] == \
        [[(a.id, 0, None)], [(b.id, 1, None)], [(c.id, 1, None)]]
    assert pl.states[(c.id, 1, None)].deps == {(b.id, 1, None)}


def test_a_dependency_cycle_is_refused():
    p = IRPrompt("x", [1, 2, 3])
    k1, k2, k3 = ("x", 1, None), ("x", 2, None), ("x", 0, None)
    states = {k1: State(k1, p, [], deps={k2}), k2: State(k2, p, [], deps={k1}), k3: State(k3, p, [])}
    with pytest.raises(CompileError, match="cycle"):
        _stages(states)


def test_independent_states_share_a_stage():
    p = IRPrompt("x", [1, 2, 3])
    keys = [("x", v, None) for v in range(3)]
    states = {k: State(k, p, []) for k in keys}
    states[keys[2]].deps = {keys[0]}
    assert [[s.key for s in stage] for stage in _stages(states)] == [[keys[0], keys[1]], [keys[2]]]


def test_coverage_is_the_union_of_reads():
    cov = _Coverage()
    assert cov.positions() == Positions.range(0, 0)              # nothing read yet
    cov.add(Positions.list([5, 3]))
    cov.add(Positions.range(1, 3))
    assert cov.positions() == Positions.list([1, 2, 3, 5])       # not contiguous: a list
    cov.add(Positions.range(4, 5))
    assert cov.positions() == Positions.range(1, 6)              # contiguous: a range
    cov.add(Positions.range(7, None))
    assert cov.positions() == Positions.range(1, None)           # open-ended wins from its start
    other = _Coverage()
    other.add(Positions.list([0]))
    cov.merge(other)
    assert cov.positions() == Positions.range(0, None)


def test_differentiability_follows_values_and_dependencies(fm):
    d = fm.spec.hidden_size
    w = torch.zeros(d, requires_grad=True)
    p, q, r = fm.prompt("A B C D"), fm.prompt("E F G H"), fm.prompt("I J K L")
    p[1][1].resid_post += w                              # p@v1: a value that requires grad
    q[1][2].resid_post = p[1][2].resid_post              # q@v1: reads a differentiable state
    pl = _plan(fm, q[0][3].resid_post, r[0][1].resid_post)
    flags = {k[0]: st.differentiable for k, st in pl.states.items()}
    assert flags == {p.id: True, q.id: True, r.id: False}
    assert all(st.on_torch for st in pl.states.values() if st.differentiable)
    # Under torch.no_grad() nothing is differentiable; what follows a trained tensor
    # (parametric: never served from the cache) does not depend on the mode.
    off = plan(fm._prompts, [q[0][3].resid_post._node, r[0][1].resid_post._node], [], fm.spec,
               differentiable=False)
    assert not any(st.differentiable or st.on_torch for st in off.states.values())
    for some in (pl, off):
        assert {k[0]: st.parametric for k, st in some.states.items()} == {p.id: True, q.id: True, r.id: False}
    g = r.generate(3)
    with pytest.raises(CompileError, match="generation"):
        plan(fm._prompts, [g[:][1].resid_post._loc.read(grad=True)], [], fm.spec, [g.run])


def test_a_prompt_read_rides_along_with_its_generation(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    g = p.generate(3)
    pl = _plan(fm, p[-1][1].resid_post, g[:][2].resid_post)
    assert list(pl.states) == [(p.id, 0, g.run.id)]
    assert pl.alias == {(p.id, 0, None): (p.id, 0, g.run.id)}
    st = pl.states[(p.id, 0, g.run.id)]
    assert {(k[0], k[1]) for k in st.coverage} == {(1, "resid_post"), (2, "resid_post")}
    a, b = witt.compute(p[-1][1].resid_post, g[:][2].resid_post)
    d = fm.spec.hidden_size
    assert a.shape == (d,) and b.shape == (2, d)


def test_what_never_rides_along(fm):
    d = fm.spec.hidden_size
    p = fm.prompt("The Eiffel Tower is in the city of")
    g = p.generate(3)
    w = torch.zeros(d, requires_grad=True)
    q = fm.prompt("The Colosseum is in the city of")
    q[1][1].resid_post += w                               # differentiable: runs on torch, alone
    gq = q.generate(3)
    pl = _plan(fm, q[-1][2].resid_post, gq[:][2].resid_post,
               p[-1][0].attn_pattern, g[:][1].resid_post)  # an attention pattern: run-sized
    assert (q.id, 1, None) in pl.states and (p.id, 0, None) in pl.states
    assert pl.alias == {}
