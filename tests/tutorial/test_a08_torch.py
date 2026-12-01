"""A08 (tutorial/08-torch-backend.md), rebuild checks: row planning in a padded
batch, sampling, and the stream edit inside a layer."""
import torch

from conftest import fp32_close
from witt.backends.base import BackendRequest
from witt.ir import Sampling
from witt.backends.torch import forward, sample
from witt.wire import Positions, WireOp, WireProgram, WireRead


def _req(n, ops=(), reads=(), new=0, **sampling):
    return BackendRequest(list(range(1, n + 1)), WireProgram(ops=list(ops), reads=list(reads)), new,
                          sampling=Sampling(**sampling))


def test_rows_of_a_left_padded_batch():
    add = WireOp(1, "resid_post", Positions.range(0, 2), "add", value=torch.ones(4))
    rd = WireRead("r", 2, "mlp_out", Positions.list([2, 0]))
    reqs = [_req(3, [add], [rd]), _req(5, [add], [rd])]
    pads, T = [2, 0], 5
    # prefill: request b's absolute position p is flat row b*T + pad_b + p
    windows = [(0 * T + 2, 0, 3), (1 * T + 0, 0, 5)]
    f = forward.plan(windows, reqs, pads, True, {}, "cpu", None, None)
    assert [e.rows.tolist() for e in f.edits[(1, "resid_post")]] == [[2, 3], [5, 6]]
    caps = f.captures[(2, "mlp_out")]
    assert [c.rows.tolist() for c in caps] == [[2, 4], [5, 7]]          # in position order
    assert [c.positions.tolist() for c in caps] == [[0, 2], [0, 2]]
    # a decode step: one row per request, at the position being computed
    f = forward.plan([(0, 3, 1), (1, 5, 1)], reqs, pads, False, {}, "cpu", None, None)
    assert f.edits == {} and f.captures == {}                           # nothing at 3 or 5
    f = forward.plan([(0, 1, 1), (1, 0, 0)], reqs, pads, False, {}, "cpu", None, None)
    assert [e.rows.tolist() for e in f.edits[(1, "resid_post")]] == [[0]]


def test_row_values_follow_their_positions():
    v = torch.arange(3.0)[:, None].expand(3, 4)
    op = WireOp(0, "embed", Positions.list([4, 0, 2]), "set", value=v)
    f = forward.plan([(0, 0, 5)], [_req(5, [op])], [0], True, {}, "cpu", None, None)
    (e,) = f.edits[(0, "embed")]
    assert e.rows.tolist() == [0, 2, 4] and e.value[:, 0].tolist() == [1.0, 2.0, 0.0]


def test_next_token_ids_of_next_logprob_reads():
    from witt.transforms import Transform
    rd = WireRead("lp", 0, "logits", Positions.range(0, 3), transform=Transform.next_logprob())
    f = forward.plan([(0, 0, 3)], [_req(3, reads=[rd])], [0], True, {}, "cpu", None, None)
    assert f.captures[(0, "logits")][0].next_ids.tolist() == [2, 3, -1]       # unknown: -1
    f = forward.plan([(0, 0, 3)], [_req(3, reads=[rd], new=2)], [0], True, {}, "cpu", None, None)
    assert f.captures[(0, "logits")][0].next_ids.tolist() == [2, 3, forward.SAMPLED]


def test_sampling():
    g = torch.Generator().manual_seed(0)
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]]))
    greedy = [_req(1), _req(1)]
    assert sample(logits, greedy, g).tolist() == [0, 2]
    top1 = [_req(1, temperature=1.0, top_k=1)] * 2
    assert sample(logits, top1, g).tolist() == [0, 2]
    nucleus = [_req(1, temperature=1.0, top_p=0.4)] * 2
    assert sample(logits, nucleus, g).tolist() == [0, 2]
    k2 = [_req(1, temperature=1.0, top_k=2), _req(1)]
    draws = torch.stack([sample(logits, k2, g) for _ in range(4000)])
    assert set(draws[:, 0].tolist()) == {0, 1} and (draws[:, 1] == 2).all()
    share = (draws[:, 0] == 0).float().mean()
    assert abs(share - 0.625) < 0.03                                   # 0.5 / (0.5 + 0.3)
    p8 = [_req(1, temperature=1.0, top_p=0.8)] * 2                     # {0, 1} reach 0.8; {2, 0} too
    draws = torch.stack([sample(logits, p8, g) for _ in range(500)])
    assert set(draws[:, 0].tolist()) == {0, 1} and set(draws[:, 1].tolist()) <= {0, 1, 2}


def test_stream_edits_inside_the_layer_match_the_oracle(torch32, oracle, tokenizer):
    spec = torch32.spec
    ids = tokenizer("The Eiffel Tower is in the city of", add_special_tokens=False)["input_ids"]
    v = torch.randn(spec.hidden_size, generator=torch.Generator().manual_seed(0))
    ops = [WireOp(1, "resid_mid", Positions.range(1, 4), "add", value=v),
           WireOp(2, "resid_mid", Positions.list([5]), "set", value=v),
           WireOp(3, "resid_mid", Positions.range(0, None), "scale", scale=0.5)]
    reads = [WireRead(f"{m}.{l}", l, m, Positions.range(0, None))
             for l in (1, 2, 3) for m in ("resid_mid", "mlp_out", "resid_post")]
    program = WireProgram(ops=ops, reads=reads)
    short = BackendRequest(ids[:4], WireProgram(reads=reads))                # pads the batch
    got = torch32.execute([short, BackendRequest(ids, program)])[1].result
    want = oracle.execute([BackendRequest(ids, program)])[0].result
    for rd in reads:
        assert fp32_close(got[rd.name], want[rd.name]), rd.name
