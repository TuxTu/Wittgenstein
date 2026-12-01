"""A05 extension (tutorial/05-edits.md, part 2): the ``reflect`` edit.

    reflect        x' = x − 2·(x·Bᵀ)·B        B (k, d) with orthonormal rows

The component of x in the span of the directions changes sign; the rest is
kept. Reflecting twice is the identity. It is an activation-dependent edit
(``edits.DEPENDENT``): the serving engines' kernels apply it with no change.
``x.reflect_(directions)`` takes any non-zero directions, (d,) or (k, d); the
compiler sends an orthonormal basis of their span, as for project_out, and a
basis that is not orthonormal is refused on the wire.
"""
import pytest
import torch

import witt
from witt import edits
from witt.backends.serving.forward import OpGroup, apply_plain, apply_stream
from witt.compile import CompileError, lower, plan
from witt.wire import WireError, WireOp, WireProgram, Positions, validate


def _close(a, b, tol=1e-4):
    return torch.allclose(a.float(), b.float(), atol=tol, rtol=tol)


def _basis(d, k=2, seed=0):
    return torch.linalg.qr(torch.randn(d, k, generator=torch.Generator().manual_seed(seed)))[0].T.contiguous()


def test_definition():
    assert "reflect" in edits.KINDS and "reflect" in edits.DEPENDENT
    x, B = torch.randn(6, 8), _basis(8)
    y = edits.apply("reflect", x, B)
    assert _close(y, x - 2 * (x @ B.T) @ B)
    assert _close(y @ B.T, -(x @ B.T))
    assert _close(edits.apply("reflect", y, B), x)                 # an involution


def test_the_engine_kernels_need_nothing_new():
    B = _basis(8)
    x = torch.randn(10, 8)
    want = x.clone()
    want[2:5] = edits.apply("reflect", x[2:5], B)
    g = OpGroup(0, "reflect", None, 1.0, B, segs=[(2, 5, None)])
    g.finalize("cpu")
    apply_plain(x, g)
    assert _close(x, want)
    c, r = torch.randn(10, 8), torch.randn(10, 8)
    want = c + r
    want[2:5] = edits.apply("reflect", want[2:5], B)
    apply_stream(c, r, g)
    assert _close(c + r, want)


def test_reflect_flips_the_projection(fm):
    d = fm.spec.hidden_size
    p = fm.prompt("The Eiffel Tower is in the city of")
    u = torch.randn(d)
    before = p[-1][2].resid_post
    p[-1][2].resid_post.reflect_(u)
    after = p[-1][2].resid_post
    b, a = witt.compute(before, after)
    un = u / u.norm()
    assert _close(a @ un, -(b @ un))
    assert _close(a - (a @ un) * un, b - (b @ un) * un)


def test_reflecting_twice_changes_nothing_downstream(fm):
    d = fm.spec.hidden_size
    p, q = fm.prompt("The Eiffel Tower is in the city of"), fm.prompt("The Eiffel Tower is in the city of")
    U = torch.randn(3, d)
    p[:, 1].resid_post.reflect_(U)
    p[:, 1].resid_post.reflect_(U)
    a, b = witt.compute(p[-1][4].resid_post, q[-1][4].resid_post)
    assert _close(a, b, 1e-3)


def test_the_wire_carries_an_orthonormal_basis(fm):
    d = fm.spec.hidden_size
    p = fm.prompt("The Eiffel Tower is in the city of")
    U = torch.randn(2, d)
    p[-1][1].mlp_out.reflect_(torch.cat([U, U[:1] * 3]))          # 3 directions, a 2-D span
    pl = plan(fm._prompts, [p[-1][2].resid_post._node], [], fm.spec)
    (op,) = lower(pl.stages[0][0], fm._prompts, fm.spec, lambda v, detach=False: v.tensor).ops
    assert op.kind == "reflect" and op.value.shape == (2, d)
    assert _close(op.value @ op.value.T, torch.eye(2))
    bad = WireProgram(ops=[WireOp(1, "mlp_out", Positions.list([0]), "reflect", value=U)])
    with pytest.raises(WireError, match="orthonormal"):
        validate(bad, fm.spec)
    q = fm.prompt("The Eiffel Tower is in the city of")
    q[-1][1].mlp_out.reflect_(torch.zeros(d))
    with pytest.raises(CompileError):
        witt.compute(q[-1][2].resid_post)


def test_groups_reflect_every_member(fm):
    d = fm.spec.hidden_size
    g = fm.prompts(["The Eiffel Tower is in the city of", "The Colosseum is in the city of"])
    u = torch.randn(d)
    before = g[:][-1][2].resid_post
    g[:][-1][2].resid_post.reflect_(u)
    b, a = witt.compute(before, g[:][-1][2].resid_post)
    un = u / u.norm()
    assert _close(a @ un, -(b @ un))
