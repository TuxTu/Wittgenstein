"""A04 (tutorial/04-wire.md), rebuild checks: positions, windows, value splitting."""
import pytest
import torch

from witt import ir
from witt.compile import CompileError, lower, plan, token_positions
from witt.wire import Positions, keep_latest, ranges_index


def test_segments_of_a_range():
    p = Positions.range(3, 8)
    assert p.segments(0, 10) == [(3, 8, 0)]          # rows 3..8 of the window, value rows from 0
    assert p.segments(5, 2) == [(0, 2, 2)]           # positions 5, 6: value rows 2, 3
    assert p.segments(8, 4) == []
    assert Positions.range(4, None).segments(10, 3) == [(0, 3, 6)]   # open-ended: every decode step


def test_segments_of_a_list_keep_value_rows():
    p = Positions.list([7, 2, 3, 9])                 # value row i belongs to the i-th position given
    assert p.segments(0, 10) == [(2, 4, 1), (7, 8, 0), (9, 10, 3)]
    assert p.segments(3, 5) == [(0, 1, 2), (4, 5, 0)]
    assert p.segments(10, 5) == []


def test_window_is_segments_as_index_tensors():
    rows, values = Positions.list([7, 2, 3]).window(0, 10)
    assert rows.tolist() == [2, 3, 7] and values.tolist() == [1, 2, 0]


def test_ranges_index_concatenates_aranges():
    assert ranges_index([(2, 4), (7, 8)]).tolist() == [2, 3, 7]
    assert ranges_index([(1, 1), (3, 5)]).tolist() == [3, 4]
    assert ranges_index([(0, 3)]).tolist() == [0, 1, 2]


def test_keep_latest_keeps_the_last_row_of_a_repeated_position():
    pos = torch.tensor([5, 3, 5, 4])
    rows = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    p, r = keep_latest(pos, rows)
    assert p.tolist() == [3, 4, 5] and r.flatten().tolist() == [1.0, 3.0, 2.0]


def test_token_positions_are_absolute():
    assert token_positions(ir.Index(-1), 6) == Positions.list([5])
    assert token_positions(ir.Index(2), 6) == Positions.list([2])
    assert token_positions(ir.Slice(2, None), 6) == Positions.range(2, None)
    assert token_positions(ir.Slice(-3, -1), 6) == Positions.range(3, 5)
    assert token_positions(ir.Slice(4, 2), 6) == Positions.range(4, 4)
    assert token_positions(ir.Items([0, -1]), 6) == Positions.list([0, 5])
    with pytest.raises(CompileError):
        token_positions(ir.Index(-7), 6)


def _ops(fm, p):
    pl = plan(fm._prompts, [p[0][0].resid_post._node], [], fm.spec)
    st = pl.states[(p.id, p.version, None)]
    return lower(st, fm._prompts, fm.spec, lambda v, detach=False: v.tensor).ops


def test_split_gives_one_value_per_layer(fm):
    d = fm.spec.hidden_size
    p = fm.prompt("one two three four")
    p[0:3][1:3].resid_post += torch.ones(d)                       # constant: sent once as (d,)
    per_layer = torch.stack([torch.full((d,), 1.0), torch.full((d,), 2.0)])
    p[0:3][1:3].mlp_out += per_layer                               # (layer, d): one row per layer
    per_token = torch.arange(3.0)[:, None].expand(3, d)
    p[0:3][2].attn_out += per_token                                # (token, d): rows per position
    ops = _ops(fm, p)
    assert [(o.layer, o.module, tuple(o.value.shape)) for o in ops] == [
        (1, "resid_post", (d,)), (2, "resid_post", (d,)),
        (1, "mlp_out", (d,)), (2, "mlp_out", (d,)),
        (2, "attn_out", (3, d))]
    assert ops[3].value[0] == 2.0 and ops[4].value[2, 0] == 2.0
    q = fm.prompt("one two three four")
    with pytest.raises(ValueError, match="broadcast"):            # the front end refuses it where written
        q[0:3][1].resid_post += torch.ones(2, d)                   # 2 rows for 3 tokens
    q._ir_prompt.patch(slice(0, 3), 1, "resid_post", "add", torch.ones(2, d))   # an IR-level patch
    with pytest.raises(CompileError, match="broadcast"):          # _split refuses it too
        _ops(fm, q)
