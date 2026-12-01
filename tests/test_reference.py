"""The oracle must be right before it can judge anything else.

Checked against facts independent of where its hooks sit: transformers' own
hidden_states/logits, algebraic identities between sites, and model.generate.
"""
import pytest
import torch

from conftest import at, encode, everywhere
from witt.backends.base import BackendRequest
from witt.wire import Positions, WireOp, WireProgram, WireRead


def _wraps(hf, outer: str, inner: str) -> bool:
    """Whether the anchor of `outer` is the module directly around `inner`'s:
    then the outer site is exactly the inner projection's output."""
    o, i = hf.layout.sites[outer][0], hf.layout.sites.get(inner, (None,))[0]
    return i is not None and o.kind == "out" and i.path.rsplit(".", 1)[0] == o.path


def test_clean_captures_match_transformers(oracle, tokenizer):
    ids = encode(tokenizer, "The capital of Australia is")
    spec = oracle.spec
    res = oracle.execute([BackendRequest(ids, WireProgram(
        reads=everywhere(spec, Positions.range(0, len(ids)))))])[0].result
    with torch.no_grad():
        out = oracle.model(torch.tensor([ids], device=oracle.device), output_hidden_states=True)
    hs = [h[0].float().cpu() for h in out.hidden_states]
    assert torch.allclose(res["embed.0"], hs[0], atol=1e-5)
    for l in range(spec.n_layers - 1):
        assert torch.allclose(res[f"resid_post.{l}"], hs[l + 1], atol=1e-4), l
    last = spec.n_layers - 1
    for l in range(spec.n_layers):
        pre = res["embed.0"] if l == 0 else res[f"resid_post.{l - 1}"]
        assert torch.allclose(res[f"resid_mid.{l}"], pre + res[f"attn_out.{l}"], atol=1e-4)
        assert torch.allclose(res[f"resid_post.{l}"], res[f"resid_mid.{l}"] + res[f"mlp_out.{l}"], atol=1e-4)
        for out_site, in_site in (("attn_out", "attn_z"), ("mlp_out", "mlp_act")):
            if f"{in_site}.{l}" not in res.reads or not _wraps(oracle, out_site, in_site):
                continue
            proj = oracle.module(oracle.layout.sites[in_site][0].path, l)
            with torch.no_grad():
                y = proj(res[f"{in_site}.{l}"].to(oracle.device))
            y = (y[0] if isinstance(y, tuple) else y).cpu()
            assert torch.allclose(y, res[f"{out_site}.{l}"], atol=1e-4), (out_site, l)
    with torch.no_grad():
        logits = oracle.model.lm_head(res[f"final_norm.{last}"].to(oracle.device)).cpu()
    cap = getattr(oracle.model.config.get_text_config(), "final_logit_softcapping", None)
    if cap:
        logits = torch.tanh(logits / cap) * cap
    assert torch.allclose(logits, out.logits[0].float().cpu(), atol=1e-3)


def test_greedy_loop_matches_generate(oracle, tokenizer):
    ids = encode(tokenizer, "Once upon a time")
    got = oracle.execute([BackendRequest(ids, WireProgram(), max_new_tokens=12)])[0].output_ids
    with torch.no_grad():
        ref = oracle.model.generate(torch.tensor([ids], device=oracle.device), max_new_tokens=12,
                                  do_sample=False, min_new_tokens=12)[0, len(ids):].tolist()
    assert got == ref


def test_set_is_exact_and_propagates(oracle, tokenizer):
    ids = encode(tokenizer, "The capital of Australia is")
    spec = oracle.spec
    l = at(spec, 0.3)
    target = torch.randn(spec.hidden_size) * 3
    prog = WireProgram(
        ops=[WireOp(l, "resid_post", Positions.list([3]), "set", value=target)],
        reads=[WireRead("post", l, "resid_post", Positions.range(0, len(ids))),
               WireRead("mid", l + 1, "resid_mid", Positions.range(0, len(ids))),
               WireRead("att", l + 1, "attn_out", Positions.range(0, len(ids)))])
    res = oracle.execute([BackendRequest(ids, prog)])[0].result
    assert torch.equal(res["post"][3], target)                    # exact in fp32
    assert torch.allclose(res["mid"][3], target + res["att"][3], atol=1e-4)
    clean = oracle.execute([BackendRequest(ids, WireProgram(reads=prog.reads))])[0].result
    assert torch.allclose(res["post"][:3], clean["post"][:3])    # causal: earlier rows untouched
    assert not torch.allclose(res["mid"][4:], clean["mid"][4:])  # later rows see the patch


def test_router_edits_act_before_expert_selection(oracle, tokenizer):
    spec = oracle.spec
    if not spec.moe_layers:
        pytest.skip("dense model")
    ids, l = encode(tokenizer, "The capital of Australia is"), spec.moe_layers[0]
    reads = [WireRead("r", l, "router_logits", Positions.range(0, len(ids))),
             WireRead("m", l, "mlp_out", Positions.range(0, len(ids)))]
    clean = oracle.execute([BackendRequest(ids, WireProgram(reads=reads))])[0].result
    flipped = -clean["r"][2]                                      # the least likely experts win
    res = oracle.execute([BackendRequest(ids, WireProgram(
        ops=[WireOp(l, "router_logits", Positions.list([2]), "set", value=flipped)],
        reads=reads))])[0].result
    assert torch.equal(res["r"][2], flipped)
    # Earlier tokens are unaffected up to fp32 rounding: grouping tokens by expert
    # changes how their sums are batched, not what they are.
    assert torch.allclose(res["m"][:2], clean["m"][:2], atol=1e-5)
    assert not torch.allclose(res["m"][2], clean["m"][2], atol=1e-3)


def test_decode_time_steering_changes_generation(oracle, tokenizer):
    ids = encode(tokenizer, "I think the weather today is")
    spec = oracle.spec
    clean = oracle.execute([BackendRequest(ids, WireProgram(), max_new_tokens=10)])[0]
    v = torch.randn(spec.hidden_size) * 20
    l = at(spec, 0.35)
    prog = WireProgram(ops=[WireOp(l, "resid_post", Positions.range(len(ids), None), "add", value=v)],
                       reads=[WireRead("r", l, "resid_post", Positions.range(0, None))])
    out = oracle.execute([BackendRequest(ids, prog, max_new_tokens=10)])[0]
    assert out.output_ids[0] == clean.output_ids[0]                 # prompt untouched -> same first token
    assert out.output_ids != clean.output_ids                       # steering bites during decode
    assert out.result.positions("r").tolist() == list(range(len(ids) + 9))


def test_a_column_edit_touches_its_columns_only(oracle, tokenizer):
    """A set on one head's slice of attn_z changes that slice, exactly, and no
    other head's (an oracle that edited the whole row would)."""
    ids = encode(tokenizer, "The capital of Australia is")
    spec = oracle.spec
    l = next(x for x in range(spec.n_layers) if spec.missing(x, "attn_z") is None)
    h, w = 1, spec.head_dim
    v = torch.randn(w) * 2
    reads = [WireRead("z", l, "attn_z", Positions.range(0, len(ids)))]
    clean = oracle.execute([BackendRequest(ids, WireProgram(reads=reads))])[0].result["z"]
    prog = WireProgram(ops=[WireOp(l, "attn_z", Positions.list([3]), "set", value=v,
                                   cols=(h * w, (h + 1) * w))], reads=reads)
    z = oracle.execute([BackendRequest(ids, prog)])[0].result["z"]
    assert torch.equal(z[3, h * w:(h + 1) * w], v)
    others = torch.ones(z.shape[1], dtype=torch.bool)
    others[h * w:(h + 1) * w] = False
    assert torch.equal(z[3, others], clean[3, others]) and torch.equal(z[:3], clean[:3])


def test_per_row_values_land_on_their_positions(oracle, tokenizer):
    """Row i of a value goes to the i-th listed position, in the order listed,
    in the prompt and at generated positions alike."""
    ids = encode(tokenizer, "The capital of Australia is")
    spec, P = oracle.spec, len(ids)
    l = at(spec, 0.5)
    rows = torch.randn(3, spec.hidden_size)
    prog = WireProgram(ops=[WireOp(l, "resid_post", Positions.list([4, 0, 2]), "set", value=rows)],
                       reads=[WireRead("h", l, "resid_post", Positions.range(0, P))])
    h = oracle.execute([BackendRequest(ids, prog)])[0].result["h"]
    assert torch.equal(h[4], rows[0]) and torch.equal(h[0], rows[1]) and torch.equal(h[2], rows[2])
    gen = WireProgram(ops=[WireOp(l, "resid_post", Positions.range(P, P + 3), "set", value=rows)],
                      reads=[WireRead("h", l, "resid_post", Positions.range(P, P + 3))])
    res = oracle.execute([BackendRequest(ids, gen, max_new_tokens=4)])[0]
    assert res.result.positions("h").tolist() == [P, P + 1, P + 2]
    assert torch.equal(res.result["h"], rows)                     # step k got row k
