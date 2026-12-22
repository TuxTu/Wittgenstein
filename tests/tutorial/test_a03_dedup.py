"""A03 extension (tutorial/03-plan.md, part 2): identical prompt states run once.

Two prompt-only states (no generation, not a replay, on the forward backend)
whose prompts have the same tokens and the same patches (the same Patch
objects, in order: at version 0, none) compute the same activations. plan()
keeps the first and aliases the others to it (``Plan.alias``, as ride-along
does), with the union of their captures. Generations are never merged: each is
its own sample.
"""
import torch

import witt
from witt.compile import plan


def _plan(fm, *values):
    return plan(fm._prompts, [v._node for v in values], [], fm.spec,
                known_runs=list(fm._runs.values()))


def test_identical_prompts_share_one_state(fm):
    a = fm.prompt("The Eiffel Tower is in the city of")
    b = fm.prompt("The Eiffel Tower is in the city of")
    pl = _plan(fm, a[-1][2].resid_post, b[-1][2].resid_post)
    assert len(pl.states) == 1
    assert pl.resolve((b.id, 0, None)) == pl.resolve((a.id, 0, None))
    x, y = witt.compute(a[-1][2].resid_post, b[-1][2].resid_post)
    assert torch.equal(x, y)
    assert len(fm.last.executed) == 1


def test_the_shared_state_serves_every_read(fm):
    a = fm.prompt("The Eiffel Tower is in the city of")
    b = fm.prompt("The Eiffel Tower is in the city of")
    pl = _plan(fm, a[-1][1].resid_post, b[0][3].mlp_out)
    (st,) = pl.states.values()
    assert {(k[0], k[1]) for k in st.coverage} == {(1, "resid_post"), (3, "mlp_out")}
    x, y = witt.compute(a[-1][1].resid_post, b[0][3].mlp_out)
    c = fm.prompt("The Eiffel Tower is in the city of")
    assert torch.allclose(x, witt.compute(c[-1][1].resid_post), atol=1e-5)
    assert torch.allclose(y, witt.compute(c[0][3].mlp_out), atol=1e-5)      # a run of one token: rounding


def test_different_tokens_or_patches_are_not_shared(fm):
    a = fm.prompt("The Eiffel Tower is in the city of")
    b = fm.prompt("The Eiffel Tower is in the city of")
    c = fm.prompt("The Colosseum is in the city of")
    b[1][1].resid_post += 1.0
    pl = _plan(fm, a[-1][2].resid_post, b[-1][2].resid_post, c[-1][2].resid_post)
    assert len(pl.states) == 3
    x, y = witt.compute(a[-1][2].resid_post, b[-1][2].resid_post)
    assert not torch.equal(x, y)


def test_a_patched_version_is_shared_by_its_own_versions_only(fm):
    a = fm.prompt("The Eiffel Tower is in the city of")
    b = fm.prompt("The Eiffel Tower is in the city of")
    before = b[-1][2].resid_post                       # b@v0: the same as a@v0
    b[1][1].resid_post += 1.0
    pl = _plan(fm, a[-1][2].resid_post, before, b[-1][2].resid_post)
    assert len(pl.states) == 2
    assert pl.resolve((b.id, 0, None)) == pl.resolve((a.id, 0, None))


def test_generations_are_never_merged(fm):
    a = fm.prompt("The Eiffel Tower is in the city of")
    b = fm.prompt("The Eiffel Tower is in the city of")
    ga, gb = a.generate(4, temperature=1.0), b.generate(4, temperature=1.0)
    pl = _plan(fm, ga[:][1].resid_post, gb[:][1].resid_post)
    assert len(pl.states) == 2


def test_states_that_depend_on_a_merged_state_follow_it(fm):
    a = fm.prompt("The Eiffel Tower is in the city of")
    b = fm.prompt("The Eiffel Tower is in the city of")
    c = fm.prompt("The Colosseum is in the city of")
    c[1][1].resid_post = b[1][1].resid_post             # c@v1 needs b@v0, which is a@v0
    pl = _plan(fm, a[-1][2].resid_post, c[-1][2].resid_post)
    assert len(pl.states) == 2 and len(pl.stages) == 2
    (dep,) = pl.states[(c.id, 1, None)].deps
    assert dep == pl.resolve((a.id, 0, None))
    witt.compute(a[-1][2].resid_post, c[-1][2].resid_post)
