"""The translation interface on its own: IR -> plan -> wire programs. CPU only."""
import pytest
import torch

from witt.compile import CompileError, lower, plan
from witt.execute import Capture, evaluate_value, materialize
from witt.ir import Apply, Prompt, Run
from witt.core.sites import ModelSpec, SiteError
from witt.wire import Positions, WireError, WireOp, WireProgram, validate

SPEC = ModelSpec(n_layers=4, hidden_size=8, n_heads=2, head_dim=4, intermediate_size=16)


def prompt(pid="p", n=6):
    return Prompt(pid, list(range(100, 100 + n)))


def _no_read(rd):
    raise AssertionError(f"no read expected, got {rd}")


def no_eval(v, detach=False):
    """Evaluate constants and torch ops; refuse reads (nothing has run)."""
    return evaluate_value(v, _no_read, detach=detach)


# -- positions ---------------------------------------------------------------

def test_window_range_and_list():
    off, vidx = Positions.range(2, 5).window(pos0=0, n=6)
    assert off.tolist() == [2, 3, 4] and vidx.tolist() == [0, 1, 2]
    off, vidx = Positions.range(2, None).window(pos0=6, n=1)       # a decode step
    assert off.tolist() == [0] and vidx.tolist() == [4]
    off, vidx = Positions.list([5, 1, 9]).window(pos0=0, n=6)
    assert off.tolist() == [1, 5] and vidx.tolist() == [1, 0]       # value rows follow list order
    off, _ = Positions.range(0, 3).window(pos0=3, n=4)              # chunk after the range
    assert off.numel() == 0


def test_window_chunked_prefill_reassembles():
    p = Positions.range(1, 9)
    got = []
    for pos0, n in ((0, 4), (4, 4), (8, 3)):                        # three prefill chunks
        off, vidx = p.window(pos0, n)
        got += list(zip((off + pos0).tolist(), vidx.tolist()))
    assert got == [(i, i - 1) for i in range(1, 9)]


# -- planning ------------------------------------------------------------------

def test_single_read_plans_one_state():
    p = prompt()
    pl = plan({"p": p}, [p.read(3, 2, "resid_post")], [], SPEC)
    assert [[s.key for s in stage] for stage in pl.stages] == [[("p", 0, None)]]
    assert pl.states[("p", 0, None)].captures == {(2, "resid_post", None, None, False): Positions.range(3, 4)}


def test_resid_pre_is_canonicalized():
    p = prompt()
    pl = plan({"p": p}, [p.read(1, 0, "resid_pre"), p.read(1, 3, "resid_pre")], [], SPEC)
    caps = pl.states[("p", 0, None)].captures
    assert set(caps) == {(0, "embed", None, None, False), (2, "resid_post", None, None, False)}


def test_cross_prompt_patch_creates_a_dependency_stage():
    p, q = prompt("p"), prompt("q")
    p.patch(3, 2, "resid_post", "set", q.read(3, 2, "resid_post"))
    pl = plan({"p": p, "q": q}, [p.read(5, 3, "resid_post")], [], SPEC)
    stages = [[s.key for s in stage] for stage in pl.stages]
    assert stages == [[("q", 0, None)], [("p", 1, None)]]
    assert pl.states[("p", 1, None)].deps == {("q", 0, None)}


def test_self_reference_reads_previous_version():
    p = prompt()
    p.patch(2, 1, "resid_post", "set", Apply(torch.mul, (p.read(2, 1, "resid_post"), 2.0)))
    pl = plan({"p": p}, [p.read(4, 3, "resid_post")], [], SPEC)
    assert [[s.key for s in stage] for stage in pl.stages] == [[("p", 0, None)], [("p", 1, None)]]


def test_captures_are_unioned_per_site():
    p = prompt()
    pl = plan({"p": p}, [p.read(1, 2, "mlp_out"), p.read(slice(3, 5), 2, "mlp_out"),
                         p.read(1, 2, "attn_out")], [], SPEC)
    caps = pl.states[("p", 0, None)].captures
    assert caps[(2, "mlp_out", None, None, False)] == Positions.list([1, 3, 4])
    assert caps[(2, "attn_out", None, None, False)] == Positions.range(1, 2)


def test_reading_generated_positions_needs_a_run():
    p = prompt()
    with pytest.raises(CompileError, match="through the generation"):
        plan({"p": p}, [p.read(slice(6, None), 1, "resid_post")], [], SPEC)
    pl = plan({"p": p}, [p.read(slice(6, None), 1, "resid_post")], [Run("p", 0, max_new_tokens=4)], SPEC)
    assert pl.states[("p", 0, None)].max_new_tokens == 4


def test_bad_sites_fail_before_anything_runs():
    p = prompt()
    with pytest.raises(SiteError):
        plan({"p": p}, [p.read(1, 9, "resid_post")], [], SPEC)
    with pytest.raises(SiteError):
        plan({"p": p}, [p.read(1, 2, "embed")], [], SPEC)
    with pytest.raises(ValueError):
        p.read(1, 2, "resid_pst")
    with pytest.raises(CompileError):
        plan({"p": p}, [p.read(-9, 1, "resid_post")], [], SPEC)


# -- lowering ------------------------------------------------------------------

def test_lower_splits_layers_and_broadcasts_tokens():
    p = prompt()
    v = torch.arange(8.0)
    p.patch(slice(1, 4), slice(0, 2), "resid_post", "add", v)
    st = plan({"p": p}, [], [Run("p", 1)], SPEC).states[("p", 1, None)]
    prog = lower(st, {"p": p}, SPEC, no_eval)
    assert [(o.layer, o.module, o.kind) for o in prog.ops] == [(0, "resid_post", "add"),
                                                              (1, "resid_post", "add")]
    assert all(tuple(o.value.shape) == (8,) for o in prog.ops)      # constant along tokens
    validate(prog, SPEC)


def test_lower_per_token_and_per_layer_values():
    p = prompt()
    vals = torch.randn(3, 2, 8)                                     # (token, layer, d)
    p.patch(slice(1, 4), slice(2, 4), "mlp_out", "set", vals)
    st = plan({"p": p}, [], [Run("p", 1)], SPEC).states[("p", 1, None)]
    prog = lower(st, {"p": p}, SPEC, no_eval)
    assert torch.equal(prog.ops[0].value, vals[:, 0]) and torch.equal(prog.ops[1].value, vals[:, 1])


def test_lower_rejects_unbroadcastable_value():
    p = prompt()
    p.patch(slice(1, 4), 2, "resid_post", "set", torch.zeros(5, 8))
    with pytest.raises(CompileError, match="broadcast"):
        plan({"p": p}, [], [Run("p", 1)], SPEC)


def test_lower_ablation_and_project_out():
    p = prompt()
    p.patch(2, 1, "attn_out", "scale", scale=0.0)
    p.patch(slice(0, None), 3, "resid_post", "project_out", torch.tensor([3.0, 4.0, 0, 0, 0, 0, 0, 0]))
    st = plan({"p": p}, [], [Run("p", 2)], SPEC).states[("p", 2, None)]
    prog = lower(st, {"p": p}, SPEC, no_eval)
    assert prog.ops[0].kind == "scale" and prog.ops[0].scale == 0.0
    basis = prog.ops[1].value
    assert torch.allclose(basis @ basis.T, torch.eye(1)) and abs(abs(basis[0, 0]) - 0.6) < 1e-6
    validate(prog, SPEC)


def test_head_slice_via_cols():
    p = prompt()
    p.patch(3, 1, "attn_z", "set", torch.zeros(4), cols=(4, 8))     # head 1 of 2, d_head 4
    st = plan({"p": p}, [], [Run("p", 1)], SPEC).states[("p", 1, None)]
    prog = lower(st, {"p": p}, SPEC, no_eval)
    assert prog.ops[0].cols == (4, 8)
    validate(prog, SPEC)


def test_patch_order_is_preserved_through_aliases():
    p = prompt()
    p.patch(2, 1, "resid_pre", "set", torch.ones(8))                # -> resid_post[0]
    p.patch(2, 0, "resid_post", "add", torch.ones(8))
    st = plan({"p": p}, [], [Run("p", 2)], SPEC).states[("p", 2, None)]
    prog = lower(st, {"p": p}, SPEC, no_eval)
    # Both are records of one tensor, in the order written: set, then add. Resolved
    # (witt/resolve.py) they are one step: a set of 1 + 1. The other order would be a set of 1.
    assert [(o.layer, o.module, o.kind) for o in prog.ops] == [(0, "resid_post", "set")]
    assert prog.ops[0].value.tolist() == [2.0] * 8
    p.patch(2, 1, "resid_pre", "set", torch.ones(8))                # the same tensor again: hides both
    st = plan({"p": p}, [], [Run("p", 3)], SPEC).states[("p", 3, None)]
    assert lower(st, {"p": p}, SPEC, no_eval).ops[0].value.tolist() == [1.0] * 8
    assert len(p.patches) == 3                                      # the records stay as written


# -- wire validation ---------------------------------------------------------------

def test_wire_round_trip_and_validation():
    prog = WireProgram(ops=[WireOp(1, "resid_post", Positions.list([2, 5]), "set",
                                   value=torch.randn(2, 8))])
    back = WireProgram.from_bytes(prog.to_bytes())
    assert torch.equal(back.ops[0].value, prog.ops[0].value)
    assert back.ops[0].positions == prog.ops[0].positions
    with pytest.raises(WireError):
        validate(WireProgram(ops=[WireOp(1, "resid_post", Positions.range(0, None), "set",
                                         value=torch.randn(3, 8))]), SPEC)
    with pytest.raises(WireError):
        validate(WireProgram(ops=[WireOp(1, "resid_pre", Positions.range(0, 2), "add",
                                         value=torch.randn(8))]), SPEC)      # non-canonical


def test_a_program_unpacks_inside_inference_mode():
    """An engine's worker may load programs under torch.inference_mode() (vLLM
    does): the tensors made there keep no version counter, and a transform
    must still be made, compared and validated."""
    from witt.transforms import Transform
    from witt.wire import WireRead
    basis = torch.randn(2, 8)
    prog = WireProgram(ops=[WireOp(1, "resid_post", Positions.range(0, 3), "add", value=torch.randn(8))],
                       reads=[WireRead("a", 1, "resid_post", Positions.range(0, 3), transform=Transform.project(basis)),
                              WireRead("b", 2, "resid_post", Positions.range(0, 3), transform=Transform.project(basis))])
    data = prog.to_bytes()
    with torch.inference_mode():
        back = WireProgram.from_bytes(data)
        validate(back, SPEC)
        ta, tb = back.reads[0].transform, back.reads[1].transform
        assert ta.arg.is_inference() and ta == tb and hash(ta) == hash(tb)   # one basis, sent once
        assert ta.stale() is None


# -- materialization ---------------------------------------------------------------

def test_materialize_shapes_follow_the_frontend_contract():
    p = prompt()
    data = {(l, "resid_post", None, None, False): Capture(torch.arange(6), torch.randn(6, 8) + l)
            for l in range(4)}
    cap = lambda key, ck: data[ck]                                  # noqa: E731
    assert materialize(p.read(3, 2, "resid_post"), {"p": p}, SPEC, cap).shape == (8,)
    assert materialize(p.read(slice(1, 4), 2, "resid_post"), {"p": p}, SPEC, cap).shape == (3, 8)
    assert materialize(p.read(3, slice(0, 2), "resid_post"), {"p": p}, SPEC, cap).shape == (2, 8)
    full = materialize(p.read(slice(1, 4), slice(0, 4), "resid_post"), {"p": p}, SPEC, cap)
    assert full.shape == (3, 4, 8) and torch.equal(full[0, 2], data[(2, "resid_post", None, None, False)].rows[1])
    with pytest.raises(CompileError, match="not computed"):
        cap2 = lambda key, ck: Capture(torch.tensor([0, 1]), torch.randn(2, 8))  # noqa: E731
        materialize(p.read(3, 2, "resid_post"), {"p": p}, SPEC, cap2)


def test_project_out_takes_a_basis_on_any_region():
    p = prompt()
    p.patch(slice(0, 6), slice(0, 2), "resid_post", "project_out", torch.randn(3, 8))
    st = plan({"p": p}, [], [Run("p", 1)], SPEC).states[("p", 1, None)]
    prog = lower(st, {"p": p}, SPEC, no_eval)
    assert [o.value.shape for o in prog.ops] == [(3, 8), (3, 8)]
    q = prompt()
    q.patch(slice(0, 6), 0, "resid_post", "project_out", torch.randn(3, 5))
    with pytest.raises(CompileError, match="width"):
        plan({"p": q}, [], [Run("p", 1)], SPEC)


def test_project_out_keeps_only_independent_directions():
    p = prompt()
    v = torch.randn(8)
    p.patch(slice(0, 6), 1, "resid_post", "project_out", torch.stack([v, 2 * v]))
    st = plan({"p": p}, [], [Run("p", 1)], SPEC).states[("p", 1, None)]
    basis = lower(st, {"p": p}, SPEC, no_eval).ops[0].value
    assert basis.shape == (1, 8) and torch.allclose(basis.abs()[0], (v / v.norm()).abs(), atol=1e-6)
    q = prompt()
    q.patch(slice(0, 6), 1, "resid_post", "project_out", torch.zeros(8))
    with pytest.raises(CompileError, match="zero"):
        plan({"p": q}, [], [Run("p", 1)], SPEC)

def test_a_long_relay_chain_plans_without_recursion():
    n = 3000                                        # far past Python's recursion limit
    ps = {f"p{i}": prompt(f"p{i}") for i in range(n)}
    for i in range(1, n):
        ps[f"p{i}"].patch(3, 2, "resid_post", "set", ps[f"p{i - 1}"].read(3, 2, "resid_post"))
    pl = plan(ps, [ps[f"p{n - 1}"].read(5, 3, "resid_post")], [], SPEC)
    assert len(pl.stages) == n and pl.stages[0][0].key == ("p0", 0, None)


def test_an_empty_selection_edits_nothing():
    p = prompt()
    p.patch(slice(3, 3), 1, "resid_post", "set", torch.zeros(0, 8))
    pl = plan({"p": p}, [p.read(5, 3, "resid_post")], [], SPEC)
    st = pl.states[("p", 1, None)]
    assert lower(st, {"p": p}, SPEC, no_eval).ops == []


def test_a_shared_value_is_not_copied():
    """One value patched into many prompts reaches every program as the same
    memory, so the wire packs it once (packing dedups by identity)."""
    v = torch.randn(8)
    ps = {f"p{i}": prompt(f"p{i}") for i in range(3)}
    for q in ps.values():
        q.patch(slice(0, 4), slice(1, 3), "resid_post", "add", v)
    ptrs = set()
    for pid, q in ps.items():
        st = plan(ps, [q.read(5, 3, "resid_post")], [], SPEC).states[(pid, 1, None)]
        ptrs |= {op.value.data_ptr() for op in lower(st, ps, SPEC, no_eval).ops}
    assert ptrs == {v.data_ptr()}


def test_a_shared_value_is_packed_once():
    from witt.packing import pack
    v = torch.randn(8)
    ps = {f"p{i}": prompt(f"p{i}") for i in range(2)}
    progs = []
    for pid, q in ps.items():
        q.patch(slice(0, 4), 1, "resid_post", "add", v)
        st = plan(ps, [q.read(5, 3, "resid_post")], [], SPEC).states[(pid, 1, None)]
        progs.append(lower(st, ps, SPEC, no_eval))
    one, two = len(pack({"a": progs[0].ops[0].value})), len(pack({"a": progs[0].ops[0].value,
                                                                   "b": progs[1].ops[0].value}))
    assert two - one < v.numel() * 4                     # the second program's value adds no bytes
