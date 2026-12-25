"""The frontend: addressing, versions, patches, generation, replay, gradients.

Semantics come from docs/frontend-design-record.md and docs/framework-design.md;
values are checked against the wire level (the same programs written by hand).
Engine from WITT_ENGINE ("torch" by default; runs on CPU with tiny checkpoints;
or a serving engine, "sglang" or "vllm").
"""
import os

import pytest
import torch

import witt
from conftest import at, random_sae, serving_args
from witt.backends.base import BackendRequest
from witt.wire import Positions, WireOp, WireProgram, WireRead

ENGINE = os.environ.get("WITT_ENGINE", "torch")


@pytest.fixture(scope="module")
def m(model_name, request):
    if ENGINE != "torch":
        model = witt.load(model_name, engine=ENGINE, engine_args=serving_args(0.4, engine=ENGINE),
                          grad_dtype=torch.float32)
        yield model
        model.engine.close()
    else:
        yield request.getfixturevalue("fm")


def close(a, b, tol):
    a, b = a.float().cpu(), b.float().cpu()
    assert a.shape == b.shape, (a.shape, b.shape)
    if ENGINE == "torch":
        assert torch.allclose(a, b, atol=tol, rtol=tol), float((a - b).abs().max())
    else:
        # bf16 engine runs batched differently, and a MoE router may pick another
        # expert for a near-tied token (seen: 0.037 on Qwen2-MoE). A misplaced
        # hook or a lost edit is O(1).
        if a.numel():
            r = float((a - b).norm() / b.norm().clamp_min(1e-6))
            assert r <= 0.1, f"relative error {r:.4f}"


TOL = 1e-4 if ENGINE == "torch" else 5e-2


# -- addressing ------------------------------------------------------------------

def test_addressing_binds_token_layer_module_left_to_right(m):
    p = m.prompt("The capital of France is Paris")
    d, T = m.spec.hidden_size, len(p)
    assert p[3][2].resid_post.shape == (d,)
    assert p[3, 2].resid_post.shape == (d,)
    assert p[3][2]["resid_post"].shape == (d,)
    assert p[:, 1:3].resid_post.shape == (T, 2, d)
    assert p[[0, 2]][-1].final_norm.shape == (2, d)
    assert p[-1].logits.shape == (m.spec.vocab_size,)
    loc = p[2][1]                                    # a reusable address prefix
    assert loc.attn_out.shape == loc.mlp_out.shape == (d,)
    with pytest.raises(KeyError, match="layer"):
        p[3]["resid_post"]
    with pytest.raises(KeyError, match="unknown module"):
        p[3][2]["resid"]
    with pytest.raises(KeyError, match="last layer"):
        p[3][0]["final_norm"]


def test_attention_heads_are_an_axis(m):
    """attn_z is (heads, head_dim): a head is an index, and still a place."""
    s = m.spec
    layer = next(l for l in range(s.n_layers) if s.missing(l, "attn_z") is None)
    p = m.prompt("one two three four")
    z = p[2][layer].attn_z
    assert z.shape == (s.n_heads, s.head_dim) and z[1].shape == (s.head_dim,)
    assert p[:, layer].attn_z[:, 1].shape == (len(p), s.head_dim)
    full, one = witt.compute(z, z[1])
    close(one, full[1], 0)
    before = witt.compute(p[2][layer].attn_z).clone()
    p[2][layer].attn_z[1] = torch.zeros(s.head_dim)       # one head, edited through the index
    after = witt.compute(p[2][layer].attn_z)
    assert float(after[1].abs().max()) == 0.0
    close(after[0], before[0], TOL)


def test_shape_errors_surface_where_written(m):
    p = m.prompt("hello world")
    with pytest.raises(RuntimeError):
        p[-1][1].resid_post + torch.zeros(5)


# -- versions and patches ----------------------------------------------------------

def test_a_held_reference_is_a_snapshot(m):
    p = m.prompt("The capital of France is")
    before = p[-1][at(m.spec, 0.8)].resid_post
    loc = p[-1]                                       # prefix snapshots now
    p[:, 1].resid_post += torch.randn(m.spec.hidden_size) * 5
    after = p[-1][at(m.spec, 0.8)].resid_post
    assert (before._loc.version, loc[at(m.spec, 0.8)].resid_post._loc.version, after._loc.version) == (0, 0, 1)
    a, b, c = witt.compute(before, loc[at(m.spec, 0.8)].resid_post, after)
    close(a, b, 0)
    assert not torch.allclose(a.float(), c.float())


def test_patch_ops_record_one_patch_each(m):
    p = m.prompt("The capital of France is")
    d = m.spec.hidden_size
    v = torch.randn(d)
    p[:, 1].resid_post += v                           # an add, not a self-reading set
    r = p[2][2].mlp_out
    r *= 0.5                                          # a scale, even without a container
    p[1][3].attn_out.zero_()
    p[:, 2].resid_post.project_out_(torch.randn(d))
    p[0][0].resid_post = torch.zeros(d)
    assert [x.op for x in p._ir_prompt.patches] == ["add", "scale", "scale", "project_out", "set"]
    assert p.version == 5


def test_patched_values_match_the_wire_program(m):
    """The frontend's patches compile to exactly what one would write by hand."""
    p = m.prompt("The capital of France is Paris and the capital of Italy is")
    s, P = m.spec, len(p)
    g = torch.Generator().manual_seed(0)
    v, t = torch.randn(s.hidden_size, generator=g), torch.randn(s.hidden_size, generator=g)
    l1, l2 = at(s, 0.2), at(s, 0.6)
    p[:, l1].resid_post += v
    p[3][l2].resid_mid = t
    got = witt.compute(p[:, at(s, 0.8)].resid_post)
    prog = WireProgram(
        ops=[WireOp(l1, "resid_post", Positions.range(0, P), "add", value=v),
             WireOp(l2, "resid_mid", Positions.list([3]), "set", value=t)],
        reads=[WireRead("r", at(s, 0.8), "resid_post", Positions.range(0, P))])
    want = m.engine.execute([BackendRequest(p.token_ids, prog)])[0].result["r"]
    close(got, want, TOL)


def test_self_reference_reads_the_previous_version(m):
    p = m.prompt("The capital of France is")
    l = at(m.spec, 0.5)
    before = witt.compute(p[2][l].mlp_out)
    p[2][l].mlp_out = p[2][l].mlp_out * 2             # reads v0, writes v1
    close(witt.compute(p[2][l].mlp_out), before * 2, TOL)


def test_patch_from_another_prompt(m):
    p = m.prompt("The Eiffel Tower is in the city of")
    q = m.prompt("The Colosseum is in the city of")
    l = at(m.spec, 0.4)
    p[2][l].resid_post = q[2][l].resid_post
    a, b = witt.compute(p[2][l].resid_post, q[2][l].resid_post)
    close(a, b, TOL)


# -- generation and replay ------------------------------------------------------------

def test_generation_is_a_root_over_generated_positions(m):
    p = m.prompt("Once upon a time")
    gen = p.generate(5)
    toks = gen.token_ids
    assert len(toks) == 5 and gen.token_ids == toks    # sampled once, then fixed
    assert "".join(gen.tokens) == m.tokenizer.decode(toks)
    h = gen[:][at(m.spec, 0.5)].resid_post
    assert h.shape == (4, m.spec.hidden_size)          # the last token is never fed
    prog = WireProgram(reads=[WireRead("r", at(m.spec, 0.5), "resid_post",
                                       Positions.range(len(p), None))])
    want = m.engine.execute([BackendRequest(p.token_ids, prog, max_new_tokens=5)])[0]
    if ENGINE == "torch":
        assert want.output_ids == toks
    # Separate engine runs batch differently: on random weights a near-tied token
    # may flip. Positions fed tokens both runs agree on are comparable.
    k = next((i for i, (a, b) in enumerate(zip(want.output_ids, toks)) if a != b), 5)
    close(witt.compute(h)[:max(0, k - 1)], want.result["r"][:max(0, k - 1)], TOL)


def test_steering_generated_positions(m):
    p = m.prompt("Once upon a time")
    clean = p.generate(6).token_ids
    p[witt.GEN][at(m.spec, 0.5)].resid_post += torch.randn(m.spec.hidden_size) * 30
    steered = p.generate(6).token_ids
    assert steered[0] == clean[0]                      # the prompt is untouched
    assert steered != clean


def test_replay_logprob_scores_the_sampled_tokens(m):
    p = m.prompt("Once upon a time")
    gen = p.generate(6, temperature=1.0)
    lp = witt.compute(gen.logprob())
    assert lp.shape == (6,) and bool((lp <= 0).all())
    again = witt.compute(gen.logprob())                # the same sample
    close(lp, again, TOL)


@pytest.mark.skipif(ENGINE != "torch", reason="finite differences need the gradient's own numerics")
def test_rollout_replay_gradient_matches_finite_differences(m):
    """Latent RL: gradient of the replayed log-probability w.r.t. a steering vector,
    against finite differences of the same replay (same sampled tokens)."""
    d, l = m.spec.hidden_size, at(m.spec, 0.4)
    w = (torch.randn(d, generator=torch.Generator().manual_seed(3)) * 0.1)
    wg = w.clone().requires_grad_(True)
    q = m.prompt("Once upon a time")
    q[witt.GEN][l].resid_post += wg
    gq = q.generate(5)                                 # rollout: engine, values detached
    toks = gq.token_ids
    loss = gq.logprob().sum()                          # replay: torch backend, on the graph
    loss.backward()                                    # as any torch loss

    def replay_logprob(vec):
        r = m.prompt(q.token_ids + toks)
        r[len(q):][l].resid_post += vec
        return witt.compute(r[len(q) - 1:len(q) + 4][-1].logits.next_logprob()).sum()

    u = torch.randn(d, generator=torch.Generator().manual_seed(4))
    u /= u.norm()
    eps = 1e-2
    with torch.no_grad():
        close(replay_logprob(w), loss.detach(), TOL)
        fd = (replay_logprob(w + eps * u) - replay_logprob(w - eps * u)) / (2 * eps)
    assert abs(float(wg.grad @ u) - float(fd)) < 2e-3 * max(1.0, abs(float(fd)))


@pytest.mark.skipif(ENGINE != "torch", reason="finite differences need the gradient's own numerics")
def test_attribution_matches_finite_differences(m):
    p = m.prompt("The capital of France is")
    s, l = m.spec, at(m.spec, 0.4)
    metric = p[-1].logits[11] - p[-1].logits[12]
    (g,) = torch.autograd.grad(metric, p[:, l].resid_post)
    assert g.shape == (len(p), s.hidden_size)
    u = torch.randn(s.hidden_size, generator=torch.Generator().manual_seed(5))
    u /= u.norm()
    eps = 1e-2

    def metric_at(delta):
        q = m.prompt(p.token_ids)
        q[2][l].resid_post += delta
        z = witt.compute(q[-1].logits)
        return z[11] - z[12]

    fd = (metric_at(eps * u) - metric_at(-eps * u)) / (2 * eps)
    assert abs(float(g[2].cpu() @ u) - float(fd)) < 2e-3 * max(1.0, abs(float(fd)))


# -- groups, chats, efficiency -------------------------------------------------------------

def test_prompt_group_stacks_reads_and_broadcasts_writes(m):
    s = m.spec
    g = m.prompts(["The capital of France is", "The capital of Italy is a city", "Hi"])
    last = g[:][-1][at(s, 0.5)].resid_post
    assert last.shape == (3, s.hidden_size)
    rows = witt.compute(last)
    for i, p in enumerate(g):
        close(rows[i], witt.compute(p[-1][at(s, 0.5)].resid_post), TOL)
    with pytest.raises(ValueError, match="ragged"):
        g[:][:][1].resid_post.shape                                 # ragged: nothing to stack
    g[:][-1][1].resid_post += torch.ones(s.hidden_size)            # broadcast
    g[:][-1][2].resid_post = torch.zeros(3, s.hidden_size)          # row per member
    assert [p.version for p in g] == [2, 2, 2]
    g[:][:][1].resid_post *= 0.5                                    # a ragged selection can be edited
    g[:][witt.ALL][1].resid_post += torch.ones(s.hidden_size)
    assert [p.version for p in g] == [4, 4, 4]
    ragged = g[:][:][1].resid_post                                  # an edit-only place: the same type
    assert type(ragged) is witt.ActivationRef and ragged.depth == 3 and "edit-only" in repr(ragged)
    ragged *= torch.ones(s.hidden_size)                             # a factor for every feature
    with pytest.raises(ValueError, match="needs the activation's own value"):
        ragged.clamp_(0, 1)                                         # a function of numbers that cannot be stacked
    with pytest.raises(ValueError, match="ragged"):
        ragged + 1
    ragged[1:] *= 2.0                                               # members 1 and 2 of it
    ragged[1:] *= torch.tensor(0.5)                                 # one factor, as a 0-d tensor: the same edit
    assert [p.version for p in g] == [5, 7, 7]


def test_chat_spans_cover_message_content(m):
    tok = m.tokenizer
    if getattr(tok, "chat_template", None) is None:
        pytest.skip("no chat template")
    c = m.chat([{"role": "user", "content": "Is Canberra the capital of Australia?"}])
    span = c.user[0]
    assert "Canberra" in tok.decode(c.token_ids[span.start:span.stop])
    assert c[span][1].resid_post.shape == (len(span), m.spec.hidden_size)
    assert c[span[-1]][1].resid_post.shape == (m.spec.hidden_size,)


def test_one_compute_is_one_backend_call_and_reuses_captures(m):
    calls = []
    real = m.executor.forward.execute

    def counting(reqs):
        calls.append(len(reqs))
        return real(reqs)

    m.executor.forward.execute = counting
    try:
        ps = [m.prompt(f"Prompt number {i} is here") for i in range(4)]
        reads = [p[-1][1].resid_post for p in ps]
        witt.compute(*reads)
        assert calls == [4]                              # all prompts batched in one call
        witt.compute(*[p[-1][1].resid_post for p in ps])
        assert calls == [4]                              # new reads: answered from captures
        [float(r.norm()) for r in reads]
        assert calls == [4]                              # read from the store again
    finally:
        m.executor.forward.execute = real


# -- what is kept (witt/store.py), on whichever engine ------------------------------------

def _returned(m) -> dict:
    """What the states of the last compute that ran were asked to return."""
    return {str(k): str(v) for key in m.last.executed
            for k, v in ((ck[:2], pos) for ck, pos in m.last.plan.states[key].fetch.items())}


def test_a_read_returns_only_what_is_blank_on_any_engine(m):
    l = at(m.spec, 0.5)
    p = m.prompt("An overlapping read, in a prompt of its own, on this engine")
    a = p[:3][l].resid_post.cpu()
    assert _returned(m) == {f"({l}, 'resid_post')": "pos[0:3]"}
    b = p[2:4][l].resid_post.cpu()                       # token 2 is kept: token 3 alone is asked for
    assert _returned(m) == {f"({l}, 'resid_post')": "pos[3:4]"}
    assert torch.equal(a[2], b[0])                       # one entry, whichever reference reads it
    whole = p[:4][l].resid_post.cpu()
    assert m.last.executed == [] and torch.equal(whole[:3], a) and torch.equal(whole[2:], b)


def test_an_edit_blanks_only_its_rectangle_on_any_engine(m):
    l, d = at(m.spec, 0.5), m.spec.hidden_size
    text = "The rectangle of an edit, in a prompt of its own, on this engine"
    p = m.prompt(text)
    n = len(p)
    whole = p[:][:].resid_post.cpu()                     # every token, every layer
    v = 0.5 * whole[3, l].float().norm() * torch.ones(d) / d ** 0.5
    p[3][l].resid_post += v
    below, before = p[:][:l].resid_post.cpu(), p[:3][:].resid_post.cpu()
    assert m.last.executed == []                         # lower layers, earlier tokens: still kept
    assert torch.equal(below, whole[:, :l]) and torch.equal(before, whole[:3])
    inside = p[:][l:].resid_post.cpu()
    assert set(_returned(m).values()) == {f"pos[3:{n}]"}     # only tokens 3 on, at layers l and above
    assert torch.equal(inside[:3], whole[:3, l:])        # the kept part of the read
    close(inside[3, 0], whole[3, l].float() + v, TOL)    # the edited unit itself
    twin = m.prompt(text)                                # the same edit made again is another record:
    twin[3][l].resid_post += v.clone()                   # nothing kept for it, a run of its own
    close(inside[3:], twin[3:][l:].resid_post, TOL)


def test_a_long_trace_and_a_decided_read_on_any_engine(m):
    l, d = at(m.spec, 0.4), m.spec.hidden_size
    text = "A long trace of edits, in a prompt of its own, on this engine"
    p, q = m.prompt(text), m.prompt(text)
    g = torch.Generator().manual_seed(0)
    steps = [0.02 * torch.randn(d, generator=g) for _ in range(60)]
    for v in steps:
        p[-1][l].resid_post += v
    q[-1][l].resid_post += sum(steps)                    # the same change as one edit
    assert len(p.edits) == 60                            # every record is kept as written
    a, b = witt.compute(p[-1][-1].resid_post, q[-1][-1].resid_post)
    close(a, b, TOL)                                     # sixty records, sent as one step
    r = m.prompt(text)
    value = torch.linspace(-1, 1, d)
    r[:][l].resid_post = value
    h = r[2][l].resid_post                               # made before the next record
    r[2][l].resid_post = 2 * value
    back = r[:][l].resid_post.cpu()
    assert m.last.executed == []                         # what was assigned is known: no run
    close(back[0], value, 1e-2)                          # (as the model's dtype holds it)
    close(back[2], 2 * value, 1e-2)
    close(h, value, 1e-2)                                # and the earlier reference its own state
    assert m.last.executed == []


def test_rollout_on_the_engine_replay_with_gradients(m):
    """The latent-RL loop on any engine: sample, replay differentiably, step."""
    d, l = m.spec.hidden_size, at(m.spec, 0.4)
    w = torch.zeros(d, requires_grad=True)
    g = m.prompts(["Once upon a time", "The weather today is"])
    g[:][witt.GEN][l].resid_post += w
    gens = g.generate(4, temperature=1.0)
    lp = gens.logprob()
    assert lp.shape == (2, 4)
    loss = -lp.sum()
    loss.backward()
    assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.norm() > 0
    assert all(len(t) == 4 for t in gens.token_ids)



# -- SAE features ----------------------------------------------------------------------

def test_feature_read_is_the_encoding_of_the_activation(m):
    sae = random_sae(m.spec.hidden_size, torch.Generator().manual_seed(3))
    p, l, ids = m.prompt("The quick brown fox jumps over the lazy dog"), at(m.spec, 0.5), [3, 7, 40]
    acts, x = witt.compute(sae.encode(p[:, l].resid_post)[..., ids], p[:, l].resid_post)
    assert acts.shape == (len(p), 3)
    close(acts, sae.encode(x.float().cpu())[:, ids], TOL)


def test_feature_edits_change_only_those_features_share(m):
    """x' = x + (f' − f)·W_dec[features]: the clamping intervention, error kept."""
    sae = random_sae(m.spec.hidden_size, torch.Generator().manual_seed(4))
    l, ids = at(m.spec, 0.5), [1, 5, 9]
    p = m.prompt("The quick brown fox jumps over the lazy dog")
    before = p[1:, l].resid_post
    p[1:, l].resid_post.set_features_(sae, ids, 4.0)
    after = p[1:, l].resid_post
    p[1:, l].resid_post.scale_features_(sae, ids, 0.0)
    ablated = p[1:, l].resid_post
    x, y, z = (t.float().cpu() for t in witt.compute(before, after, ablated))
    f = sae.encode(x)[:, ids]
    close(y, x + (4.0 - f) @ sae.W_dec[ids], TOL)
    close(z, y - sae.encode(y)[:, ids] @ sae.W_dec[ids], TOL)


# -- lens and top-k ----------------------------------------------------------------------

def test_lens_of_the_last_layer_is_the_logits(m):
    p, last, toks = m.prompt("The capital of France is Paris, and of Italy"), m.spec.n_layers - 1, [5, 17, 300]
    lens = p[:, last].resid_post.lens()
    a, b = witt.compute(lens.log_softmax(-1)[..., toks], p[:].logits.log_softmax(-1)[..., toks])
    assert a.shape == (len(p), 3)
    close(a, b, 1e-3)


def test_a_few_tokens_logits_take_only_their_rows_of_the_head(m):
    """logits[..., ids], directly, past a slice of the vocabulary or through a lens,
    unembeds just those tokens: the numbers the whole row gives at them."""
    p, l, toks = m.prompt("The capital of France is Paris, and of Italy"), at(m.spec, 0.5), [5, 17, 300]
    few, sliced, lensed, logits, lens = witt.compute(
        p[:].logits[..., toks], p[:].logits[..., 3:400][..., [t - 3 for t in toks]],
        p[:, l].resid_post.lens()[..., toks], p[:].logits, p[:, l].resid_post.lens())
    caps = [str(k[3].describe()) for k in next(iter(m.last.plan.states.values())).captures if k[3]]
    assert sum(c == "gather" for c in caps) == 2 and "lens>gather" in caps
    logits, lens = logits.float().cpu(), lens.float().cpu()
    assert few.shape == sliced.shape == lensed.shape == (len(p), 3)
    close(few, logits[..., toks], TOL)
    close(sliced, logits[..., toks], TOL)
    close(lensed, lens[..., toks], TOL)


def test_topk_returns_the_largest_entries_and_their_indices(m):
    p, l = m.prompt("The capital of France is Paris, and of Italy"), at(m.spec, 0.6)
    vals, idx = p[:, l].resid_post.lens().topk(4)
    full_vals, full_idx = p[-1].logits.topk(4)
    v, i, fv, fi, logits = witt.compute(vals, idx, full_vals, full_idx, p[-1].logits)
    assert v.shape == (len(p), 4) and i.dtype == torch.long and fi.shape == (4,)
    assert bool((v[:, :-1] >= v[:, 1:]).all())                              # descending
    logits = logits.float().cpu()
    close(fv, logits.topk(4).values, TOL)
    close(logits[fi.cpu()], fv, TOL)                                         # indices index the values


def test_tuned_lens_is_the_lens_of_the_translated_stream(m):
    d, l, toks = m.spec.hidden_size, at(m.spec, 0.5), [5, 17]
    g = torch.Generator().manual_seed(8)
    a, b = torch.randn(d, d, generator=g) * 0.02, torch.randn(d, generator=g) * 0.1
    p = m.prompt("The quick brown fox jumps over the lazy dog")
    q = m.prompt(p.token_ids)
    x = q[:, l].resid_post
    x += x @ a + b                                       # the translation, as an edit
    tuned, by_hand = witt.compute(p[:, l].resid_post.lens((a, b)).log_softmax(-1)[..., toks],
                                  q[:, l].resid_post.lens().log_softmax(-1)[..., toks])
    close(tuned, by_hand, 1e-3)


# -- attention patterns ----------------------------------------------------------------

def test_attention_patterns_are_served_wherever_the_engine_runs(m):
    """attn_pattern runs on the torch backend whatever the engine: (heads, keys) per
    query, causal, a head an index."""
    s = m.spec
    l = next(l for l in range(s.n_layers) if s.missing(l, "attn_pattern") is None)
    p = m.prompt("The quick brown fox jumps over the lazy dog")
    P, H = len(p), s.n_heads
    pat = p[:, l].attn_pattern
    assert pat.shape == (P, H, P)
    full, one, logits = witt.compute(pat, p[:, l].attn_pattern[:, 1], p[-1].logits)
    full = full.float()
    assert torch.allclose(one.float(), full[:, 1], atol=1e-6)
    assert float(full.transpose(0, 1).triu(1).abs().max()) == 0.0
    gen = p.generate(3)
    g = witt.compute(gen[:][l].attn_pattern)
    assert g.shape == (2, H, P + 2)
    assert float(g.float()[0, :, P + 1].abs().max()) == 0.0   # not yet computed


def test_lowrank_intervention_learns_through_rollout_and_replay(m):
    """An activation-dependent intervention on generated positions: applied as
    x + (x·A + b)·B, and differentiable through the replay."""
    d, l, r = m.spec.hidden_size, at(m.spec, 0.4), 2
    g = torch.Generator().manual_seed(9)
    a = (torch.randn(d, r, generator=g) / d ** 0.5).requires_grad_(True)
    b = torch.zeros(r, requires_grad=True)
    B = (torch.randn(r, d, generator=g) * 0.1).requires_grad_(True)
    p = m.prompt("Once upon a time")
    before = p[:, l].resid_post
    p[:, l].resid_post.add_lowrank_(a, b, B)
    x, y = witt.compute(before, p[:, l].resid_post)
    want = x.float().cpu() + (x.float().cpu() @ a.detach() + b.detach()) @ B.detach()
    close(y, want, TOL)
    q = m.prompt("Once upon a time")
    q[witt.GEN][l].resid_post.add_lowrank_(a, b, B)
    loss = -q.generate(3, temperature=1.0).logprob().sum()
    loss.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (a, b, B))
    assert float(a.grad.norm()) > 0 and float(B.grad.norm()) > 0


def test_values_of_forward_states_feed_differentiable_patches(m):
    """A cached, non-differentiable read multiplied by a parameter: the product
    saves the read for backward, so it must be an ordinary tensor."""
    d, l = m.spec.hidden_size, at(m.spec, 0.5)
    q = m.prompt("The Colosseum is in the city of")
    witt.compute(q[:, l].resid_post)                    # cached first, on the engine
    w = torch.ones(d, requires_grad=True)
    p = m.prompt(q.token_ids)
    p[:, l].resid_post = q[:, l].resid_post * w
    p[-1].logits.log_softmax(-1)[[5, 9]].sum().backward()
    assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.norm() > 0


def test_top_k_one_samples_greedily(m):
    """Every token sampled with top_k=1 has the largest logit at its step. (Not
    "equals the greedy sample": with random weights two bf16 logits can tie
    exactly, and argmax and top-k break the tie differently.)"""
    p = m.prompt("Once upon a time")
    g = p.generate(5, temperature=1.0, top_k=1)
    first, rest = witt.compute(p[-1].logits, g[:].logits)
    logits = torch.cat([first.float().reshape(1, -1), rest.float()])
    for step, tok in enumerate(g.token_ids):
        assert float(logits[step, tok]) == float(logits[step].max()), step
    with pytest.raises(ValueError, match="top_p"):
        p.generate(3, top_p=0.0)


def test_attention_knockout_wherever_the_engine_runs(m):
    s = m.spec
    l = next(l for l in range(s.n_layers) if s.missing(l, "attn_pattern") is None)
    p = m.prompt("The quick brown fox jumps over the lazy dog")
    P, H = len(p), s.n_heads
    before = p[-1].logits
    p[1:, l].attn_pattern[:, 0].block_([0])            # head 0: an index
    pat, after, b = witt.compute(p[:, l].attn_pattern, p[-1].logits, before)
    pat = pat.float()
    assert float(pat[1:, 0, 0].abs().max()) == 0.0 and float(pat[1:, 1:, 0].abs().max()) > 0
    assert not torch.allclose(after.float(), b.float())
    with pytest.raises(TypeError, match="block"):
        p[:, l].attn_pattern[:, 0] = torch.zeros(P)
    q = m.prompt(p.token_ids)                          # recorded on the prompt, valid in a run
    q[witt.GEN][l].attn_pattern[:, 0].block_([0])      # with more keys than the prompt has
    g = witt.compute(q.generate(4)[:][l].attn_pattern).float()
    assert g.shape == (3, H, P + 3)
    assert float(g[:, 0, 0].abs().max()) == 0.0 and float(g[:, 0, 1:].sum(-1).min()) > 0


# -- monitoring ------------------------------------------------------------------------

def test_monitor_reports_every_position_as_it_is_computed(m):
    """Each generated position is reported once, in order, while the run goes on,
    with the token fed in there and every value's row: the rows of the whole
    values, which are kept as any computed value."""
    s = m.spec
    l, n = at(s, 0.5), 12
    g = m.prompt("The quick brown fox jumps over the lazy").generate(n)
    u = torch.randn(2, s.hidden_size)
    score = g[:][l].resid_post @ u.T                      # a projection, where the activation is
    mon = witt.monitor(g, score=score, top=g[:][-1].logits.topk(3),
                       h=g[:][[0, l]].resid_post, norm=g[:][l].resid_post.float().norm(dim=-1))
    evs = list(mon)
    P, full = len(g.prompt), mon.values
    assert [e.step for e in evs] == list(range(n - 1)) and [e.position for e in evs] == [P + i for i in range(n - 1)]
    assert [e.token for e in evs] == g.token_ids[:n - 1]
    assert evs[0].time < mon.elapsed                      # reported before the run returned
    assert all(a.time <= b.time for a, b in zip(evs, evs[1:]))
    for i, e in enumerate(evs):
        assert torch.equal(e["score"], full["score"][i]) and torch.equal(e["h"], full["h"][i])
        assert torch.equal(e["top"][1], full["top"][1][i]) and torch.equal(e["top"][0], full["top"][0][i])
        assert torch.allclose(e["norm"], full["norm"][i])
        assert (e.previous is None) == (i == 0) and (i == 0 or e.previous.token == evs[i - 1].token)
    assert torch.equal(witt.compute(score), full["score"])     # kept, as any computed value
    assert evs[3].token_ids == g.token_ids[:4] and evs[3].piece == m.tokenizer.decode([g.token_ids[3]])


def test_monitor_triggers_on_tokens_text_and_values(m):
    l = at(m.spec, 0.5)
    g = m.prompt("One, two, three, four,").generate(10)
    toks = g.token_ids[:9]
    u = torch.randn(1, m.spec.hidden_size)
    score = g[:][l].resid_post @ u.T
    fired = witt.monitor(g, when=toks[4], s=score).run()             # replayed: sampled before
    assert [e.step for e in fired] == [i for i, t in enumerate(toks) if t == toks[4]]
    text = m.tokenizer.decode(toks[5:7])
    fired = witt.monitor(g, when=[text], s=score).run()
    assert fired and 6 in [e.step for e in fired]
    every = witt.monitor(g, s=score).run()
    tau = float(torch.stack([e["s"][0] for e in every]).median())
    seen = []
    fired = witt.monitor(g, when=lambda e: float(e["s"][0]) > tau, s=score).run(seen.append)
    assert [e.step for e in fired] == [e.step for e in every if float(e["s"][0]) > tau] == [e.step for e in seen]


def test_monitor_of_a_group_reports_each_member(m):
    l = at(m.spec, 0.5)
    gg = m.prompts(["Hello there, my friend", "One two three"]).generate(6)
    u = torch.randn(1, m.spec.hidden_size)
    mon = witt.monitor(gg, s=gg[:][:][l].resid_post @ u.T)
    evs = list(mon)
    for i in range(2):
        mine = [e for e in evs if e.member == i]
        assert [e.step for e in mine] == list(range(5)) and [e.token for e in mine] == gg[i].token_ids[:5]
        assert torch.equal(torch.stack([e["s"] for e in mine]), mon.values["s"][i])


def test_monitor_values_belong_to_the_generation(m):
    l = at(m.spec, 0.5)
    p = m.prompt("The capital of France is")
    g = p.generate(4)
    with pytest.raises(ValueError, match="generation it"):
        witt.monitor(g, h=p[-1:][l].resid_post)
    with pytest.raises(ValueError, match="range of positions"):
        witt.monitor(g, h=g[0][l].resid_post)

    def computes(ev):
        witt.compute(p[-1].logits)
    with pytest.raises(RuntimeError, match="cannot compute"):
        witt.monitor(g, h=g[:][l].resid_post).run(computes)


# -- latent reasoning ------------------------------------------------------------------

def test_latent_generation_feeds_states_back_and_replays_them(m):
    s = m.spec
    last, l, k = s.n_layers - 1, at(s, 0.5), 3
    p = m.prompt("Question: what is two plus three? Answer:")
    gen = p.generate(7, latent=k)
    moe = [j for j in s.moe_layers if j <= l]
    fed, src_prompt, src_gen, post, *routers = witt.compute(
        gen[:k][0].embed, p[-1][last].final_norm, gen[:k - 1][last].final_norm, gen[:][l].resid_post,
        *[gen[:][j].router_logits for j in moe])
    assert torch.equal(fed[0].float(), src_prompt.float())   # the last prompt state, fed back
    assert torch.equal(fed[1:].float(), src_gen.float())
    # New reads of the kept sample replay it as a prefill, fed inputs included.
    basis = torch.linalg.qr(torch.randn(s.hidden_size, 4))[0].T.contiguous()
    eye = torch.eye(s.n_experts or 1)
    out = witt.compute(gen[:][l].resid_post @ basis.T,
                       *[gen[:][j].router_logits @ eye for j in moe])
    replayed, *replay_routers = out if isinstance(out, list) else [out]
    keep = same_experts(m, routers, replay_routers, len(post))
    assert keep.sum() >= len(keep) - 1, "more than one row routed differently"
    close(replayed.float().cpu()[keep], (post.float().cpu() @ basis.T)[keep], max(TOL, 1e-3))


def same_experts(m, during, replay, rows: int) -> torch.Tensor:
    """Rows routed to the same experts at every MoE layer in the generation
    (``during``) and in its replay. A bf16 near-tie can route a row to other
    experts in one of the two, after which the row is not comparable (seen:
    Qwen3-Next on vLLM, one row in six, 57% off at that layer's mlp_out); fed
    states carry the generation's own rounding forward."""
    keep = torch.ones(rows, dtype=torch.bool)
    if not during:
        return keep
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(m.path).get_text_config()
    k = next((getattr(cfg, a) for a in ("num_experts_per_tok", "experts_per_token", "moe_topk")
              if getattr(cfg, a, None)), 2)
    for a, b in zip(during, replay):
        ta = a.float().cpu().topk(k, -1).indices.sort(-1).values
        tb = b.float().cpu().topk(k, -1).indices.sort(-1).values
        keep &= (ta == tb).all(-1)
    return keep


def test_latent_rollouts_train_through_the_replay(m):
    d, l, k = m.spec.hidden_size, at(m.spec, 0.4), 2
    w = torch.zeros(d, requires_grad=True)
    q = m.prompts(["Once upon a time", "The weather today is"])
    q[:][witt.GEN][l].resid_post += w
    gens = q.generate(5, temperature=1.0, latent=k)
    loss = -gens.logprob()[:, k:].sum()                     # the language after the thoughts
    loss.backward()
    assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.norm() > 0
    with pytest.raises(ValueError, match="latent"):
        m.prompt("x").generate(3, latent=3)


def test_gradients_through_thoughts_match_finite_differences(m):
    """logprob(through_thoughts=True) backpropagates along the chain of fed states;
    the default stops at each feedback edge, which gives another gradient."""
    d, l, k = m.spec.hidden_size, at(m.spec, 0.3), 3
    w = torch.zeros(d, requires_grad=True)
    p = m.prompt("Question: what is two plus three? Answer:")
    p[witt.ALL][l].resid_post += w
    gen = p.generate(7, latent=k)
    gen.token_ids                                         # the rollout, fixed from here on
    f = lambda through: witt.compute(gen.logprob(through_thoughts=through))[k:].sum()  # noqa: E731
    attn = m.spec.attn_layers
    if attn is not None and len(attn) < m.spec.n_layers:  # linear attention: not through the chain
        from witt.backends.base import BackendError
        with pytest.raises(BackendError, match="softmax attention"):
            f(True)
        return
    (g_chain,) = torch.autograd.grad(f(True), [w])
    (g_cut,) = torch.autograd.grad(f(False), [w])
    v = torch.randn(d, generator=torch.Generator().manual_seed(2))
    v /= v.norm()
    eps = 1e-3          # 1e-2 already crosses an expert switch on MoE models (routing is discrete)
    with torch.no_grad():
        w += eps * v
        up = float(f(True))
        w -= 2 * eps * v
        down = float(f(True))
        w += eps * v
    fd = (up - down) / (2 * eps)
    assert abs(float(g_chain @ v) - fd) < 2e-2 * max(1.0, abs(fd))
    assert not torch.allclose(g_chain, g_cut)


# -- edge cases the frontend must get right ---------------------------------------------

def test_a_small_cache_never_drops_what_a_running_compute_reads(m):
    """Captures are evicted between computes, never while a plan still needs them."""
    saved, m.executor.cache_bytes = m.executor.cache_bytes, 1
    try:
        l = at(m.spec, 0.5)
        clean = m.prompt("The Eiffel Tower is in the city of")
        corrupt = m.prompt("The Colosseum is in the city of")
        corrupt[2][l].resid_post = clean[2][l].resid_post        # stage 0 clean, stage 1 corrupt
        a, b = witt.compute(clean[-1].logits[[5, 6]], corrupt[:, l].resid_post)
        assert a.shape == (2,) and b.shape == (len(corrupt), m.spec.hidden_size)
    finally:
        m.executor.cache_bytes = saved


def test_gradients_at_generated_positions_are_refused_clearly(m):
    from witt.compile import CompileError
    gen = m.prompt("Once upon a time").generate(3)
    with pytest.raises(CompileError, match="generation"):
        torch.autograd.grad(gen[0][1].resid_post.sum(), gen[0][1].resid_post)


def test_group_writes_and_readouts_apply_to_every_member(m):
    d, l = m.spec.hidden_size, at(m.spec, 0.4)
    g = m.prompts(["The capital of France is", "The capital of Spain is"])
    h = g[:][-1][l].resid_post
    h += torch.randn(d)                                       # an edit, at layer l
    g[:][-1][l + 1].resid_post = h                            # a write of its value, at l + 1
    assert [p.version for p in g] == [2, 2]
    values, ids = g[:][-1].logits.topk(3)                     # per member, on the device
    lp = g[:][-1].logits.log_softmax(-1)[..., [5, 7]]
    assert values.shape == ids.shape == (2, 3) and lp.shape == (2, 2)
    v, i, logits = witt.compute(values, ids, g[:][-1].logits)
    logits = logits.float().cpu()
    close(v, logits.topk(3).values, TOL)                     # the top values (ties may reorder)
    close(v, logits.gather(-1, i.cpu()), TOL)                 # at the indices reported


def test_misplaced_readouts_fail_where_written(m):
    p = m.prompt("The capital of France is")
    with pytest.raises(ValueError, match="next_logprob"):
        p[-1][1].resid_post.next_logprob()               # of an activation that is not logits
    with pytest.raises(TypeError, match="next_logprob"):
        p[-1].logits.softmax(-1).next_logprob()          # of a value computed from logits
    with pytest.raises(TypeError, match="lens"):
        p[-1][1].mlp_out.lens()
    with pytest.raises(RuntimeError):
        p[-1][1].resid_post @ torch.randn(m.spec.hidden_size + 1, 2)


def test_empty_and_repeated_selections(m):
    p = m.prompt("The capital of France is")
    empty = p[3:3][1].resid_post
    assert empty.shape == (0, m.spec.hidden_size)
    assert witt.compute(empty).shape == (0, m.spec.hidden_size)
    with pytest.raises(ValueError, match="twice"):
        p[[1, 1]][0].resid_post
    # A boolean mask is never read as positions 0 and 1: refused, or (the
    # tutorial's A01 extension) the positions it marks.
    def same(ref, want):
        try:
            got = ref()
        except TypeError as e:
            assert "boolean mask" in str(e)
        else:
            assert torch.equal(*witt.compute(got, want))

    tokens, layers = torch.zeros(len(p), dtype=torch.bool), torch.zeros(m.spec.n_layers, dtype=torch.bool)
    tokens[2] = layers[2] = True
    for t, l in ((tokens, layers), (tokens.tolist(), layers.tolist())):
        same(lambda: p[t][1].resid_post, p[[2]][1].resid_post)
        same(lambda: p[1][l].resid_post, p[1][[2]].resid_post)
    g = p.generate(3)
    same(lambda: g[[False, True]][1].resid_post, g[[1]][1].resid_post)
