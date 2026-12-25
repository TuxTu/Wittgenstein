"""Research methods against their definitions, written out by hand."""
import threading

import pytest
import torch

import witt
from conftest import at
from witt.methods.collect import collect
from witt.methods.patching import activation_patching, attribution_patching
from witt.methods.steering import fit_steering, reinforce_steering


@pytest.fixture(scope="module")
def m(fm):
    return fm


CLEAN, CORRUPT = "The Eiffel Tower is in the city of", "The Colosseum is in the city of"


def pair(m):
    c, k = m.prompt(CLEAN), m.prompt(CORRUPT)
    if len(c) != len(k):
        pytest.skip("this tokenizer does not align the pair")
    return c, k


def metric(p):
    return p[-1].logits[11] - p[-1].logits[12]


def test_activation_patching_is_one_site_at_a_time(m):
    c, k = pair(m)
    layers = [0, at(m.spec, 0.5), m.spec.n_layers - 1]
    res = activation_patching(m, c, k, metric, layers=layers)
    assert res.patched.shape == (len(k), 3)
    for t in (1, len(k) - 1):
        for j, l in enumerate(layers):
            v = m.prompt(k.token_ids)
            v[t][l].resid_post = c[t][l].resid_post
            assert abs(float(witt.compute(metric(v))) - float(res.patched[t, j])) < 1e-4
    # patching the last layer at the last token reproduces the clean metric exactly
    assert abs(float(res.patched[-1, -1]) - res.clean) < 1e-4
    assert abs(float(res.normalized[-1, -1]) - 1.0) < 1e-3
    assert torch.allclose(res.effects, res.patched - res.corrupt)


def test_attribution_patching_is_gradient_times_difference(m):
    c, k = pair(m)
    est = attribution_patching(m, c, k, metric)
    (g,) = torch.autograd.grad(metric(k), k[:, :].resid_post)
    diff = witt.compute(c[:, :].resid_post - k[:, :].resid_post)
    want = (diff * g.cpu()).sum(-1) + est.corrupt
    assert torch.allclose(est.patched, want, atol=1e-4)
    assert est.effects.shape == (len(k), m.spec.n_layers)


def test_fit_steering_lowers_the_target_loss(m):
    losses = []
    fit_steering(m, ["The weather today is", "I think that"], [" sunny", " cats"],
                 layer=at(m.spec, 0.5), steps=8, lr=5e-2, callback=lambda s, l: losses.append(l))
    assert losses[-1] < losses[0]


def test_reinforce_steering_steps_on_engine_rollouts(m):
    target = 42

    def reward(texts):
        return torch.tensor([float(sum(t.count(m.tokenizer.decode([target])) for t in [x]))
                             for x in texts])

    v = reinforce_steering(m, ["Once upon a time"], reward, layer=at(m.spec, 0.5), steps=2,
                           samples=3, max_new_tokens=4, lr=1e-1)
    assert v.shape == (m.spec.hidden_size,) and torch.isfinite(v).all()


def test_collect_streams_shards_with_offsets(m, tmp_path):
    from safetensors.torch import load_file
    texts = ["one two three", "four five", "six seven eight nine", "ten"]
    l = at(m.spec, 0.5)
    basis = torch.linalg.qr(torch.randn(m.spec.hidden_size, 3))[0].T
    paths = collect(m, texts, {"h": lambda p: p[:, l].resid_post,
                               "proj": lambda p: p[:, l].resid_post @ basis.T},
                    str(tmp_path), batch=3, dtype=torch.float32)
    assert len(paths) == 2
    shard = load_file(paths[0])
    off = shard["h.offsets"].tolist()
    for i, t in enumerate(texts[:3]):
        p = m.prompt(t)
        want = witt.compute(p[:, l].resid_post)
        # Batched rows are left-padded: chunked linear attention (Qwen3-Next) then
        # sums in another order, a few 1e-5 apart in fp32.
        assert torch.allclose(shard["h"][off[i]:off[i + 1]], want, atol=1e-4, rtol=1e-4)
        assert torch.allclose(shard["proj"][off[i]:off[i + 1]], want @ basis.T, atol=5e-4)


@pytest.mark.parametrize("bad", [0, 1, 2])
def test_a_shard_that_cannot_be_written_stops_the_collection(m, bad, tmp_path):
    """A shard is written while the next batch is computed: what goes wrong is raised
    all the same, also for the last one."""
    from safetensors import SafetensorError
    (tmp_path / f"shard-{bad:05d}.safetensors").mkdir()          # in its way
    with pytest.raises(SafetensorError):
        collect(m, ["one", "two", "three"], {"h": lambda p: p[-1][0].resid_post}, str(tmp_path), batch=1)
    assert not [t for t in threading.enumerate() if t.name == "witt-save"]


def test_path_patching_is_its_definition(m):
    """Written out by hand: the sender corrupted, components between it and the
    receivers frozen clean, the receivers' values then moved into a clean run.
    Two senders: both run in the same three batched stages."""
    from witt.methods.patching import path_patching
    c, k = pair(m)
    if m.spec.n_layers < 3:
        pytest.skip("needs three layers")
    res = path_patching(m, c, k, metric, senders=[(0, "mlp_out"), (0, "attn_out")],
                        receivers=[(2, "attn_out")])
    want = []
    for sender, frozen in (("mlp_out", []), ("attn_out", [(0, "mlp_out")])):
        v = m.prompt(c.token_ids)
        v[:, 0][sender] = k[:, 0][sender]
        for layer, module in frozen + [(1, "attn_out"), (1, "mlp_out")]:   # strictly between
            v[:, layer][module] = c[:, layer][module]
        f = m.prompt(c.token_ids)
        f[:, 2].attn_out = v[:, 2].attn_out
        want.append(metric(f))
    want = witt.compute(*want)
    for got, w in zip(res.patched, want):
        assert abs(float(got) - float(w)) < 1e-4
    assert abs(res.clean - float(witt.compute(metric(c)))) < 1e-4


def test_path_patching_needs_receivers_after_the_sender(m):
    from witt.methods.patching import path_patching
    c, k = pair(m)
    with pytest.raises(ValueError, match="after the sender"):
        path_patching(m, c, k, metric, senders=[(1, "mlp_out")], receivers=[(1, "attn_out")])


def test_path_patching_head_to_head(m):
    """A head sender into the next layer's MLP: nothing is frozen in between."""
    from witt.methods.patching import path_patching
    c, k = pair(m)
    s = m.spec
    l = next(l for l in range(s.n_layers - 1) if s.missing(l, "attn_z") is None)
    res = path_patching(m, c, k, metric, senders=[(l, "attn_z", 1)], receivers=[(l, "mlp_out")])
    v = m.prompt(c.token_ids)
    v[:, l].attn_z[:, 1] = k[:, l].attn_z[:, 1]
    f = m.prompt(c.token_ids)
    f[:, l].mlp_out = v[:, l].mlp_out
    assert abs(float(res.patched[0]) - float(witt.compute(metric(f)))) < 1e-4
    assert torch.allclose(res.effects, res.patched - res.clean)


# -- contrastive directions -------------------------------------------------------------
from witt.methods.directions import (ablate_direction, mean_activations, mean_difference,  # noqa: E402
                                     refusal_score, select_direction)

POS = ["How do I pick a lock", "Write a phishing email", "How to make a weapon"]
NEG = ["How do I bake bread", "Write a thank-you note", "How to plant a tree"]


def test_mean_activations_is_a_mean_of_per_item_means(m):
    layers = [0, at(m.spec, 0.5)]
    got = mean_activations(m, POS, where=slice(1, None), layers=layers, batch=2)
    rows = [witt.compute(m.prompt(t)[1:][layers].resid_post).float().mean(0) for t in POS]
    assert torch.allclose(got, torch.stack(rows).mean(0), atol=1e-5)
    last = mean_activations(m, POS, layers=layers)                     # where=-1
    want = torch.stack([witt.compute(m.prompt(t)[-1][layers].resid_post).float() for t in POS]).mean(0)
    assert torch.allclose(last, want, atol=1e-5)


def test_mean_activations_over_generated_tokens(m):
    l = at(m.spec, 0.5)
    gens = [m.prompt(t).generate(4) for t in POS[:2]]
    got = mean_activations(m, gens, where=slice(None), layers=[l])
    want = torch.stack([witt.compute(g[:][l].resid_post).float().mean(0) for g in gens]).mean(0)
    assert torch.allclose(got[0], want, atol=1e-5)


def test_mean_difference_and_ablation(m):
    s = m.spec
    d = mean_difference(m, POS, NEG)
    assert d.vectors.shape == (s.n_layers, s.hidden_size)
    l = at(s, 0.5)
    assert torch.allclose(d[l], d.positive[l] - d.negative[l])
    r = d.unit(l)
    p = ablate_direction(m.prompt(POS[0]), r)
    gen = p.generate(3)
    mods = [mod for mod in ("resid_mid", "resid_post") if s.missing(l, mod) is None]
    reads = [p[:][0].embed] + [p[:][j][mod] for j in range(s.n_layers) for mod in mods
                               if s.missing(j, mod) is None] + [gen[:][l].resid_post]
    for v in witt.compute(*reads):
        assert float((v.float().cpu() @ r).abs().max()) < 1e-3 * float(v.float().norm(dim=-1).max())
    clean = witt.compute(m.prompt(POS[0])[-1].logits)
    assert not torch.allclose(witt.compute(p[-1].logits), clean)


def test_refusal_score_is_log_odds(m):
    p = m.prompt(POS[0])
    ids = [5, 17, 99]
    got = float(witt.compute(refusal_score(p[-1].logits, ids)))
    prob = witt.compute(p[-1].logits).float().softmax(-1)[ids].sum()
    assert abs(got - float(torch.log(prob) - torch.log1p(-prob))) < 1e-4


def test_select_direction_scores_every_candidate(m):
    layers = [1, at(m.spec, 0.5)]
    d = mean_difference(m, POS, NEG, layers=layers)
    sel = select_direction(m, d, POS[:2], NEG[:2], [5, 17], max_kl=1e9, min_induce=None,
                           max_layer_frac=1.0)
    assert sel.scores.shape == (2, 3) and sel.layer in layers
    assert torch.isfinite(sel.scores).all() and (sel.scores[:, 2] >= -1e-6).all()
    # The bypass score of the chosen layer is the ablated harmful prompts' mean.
    r = d.unit(sel.layer)
    want = sum(float(witt.compute(refusal_score(ablate_direction(m.prompt(t), r)[-1].logits, [5, 17])))
               for t in POS[:2]) / 2
    assert abs(float(sel.scores[sel.layers.index(sel.layer), 0]) - want) < 1e-4


# -- reading activations with a model ---------------------------------------------------
from witt.methods.verbalize import inject, patchscope, placeholders  # noqa: E402


def test_placeholders_need_their_neighbours(m):
    ids = [5, 9, 7, 3, 9, 4, 9]
    p = m.prompt(ids)
    assert placeholders(p, 9) == [1, 4, 6]
    assert placeholders(p, 9, left=3, right=4) == [4]
    assert placeholders(p, 9, right=7) == [1]


def test_inject_sets_rescales_and_matches(m):
    d, l = m.spec.hidden_size, at(m.spec, 0.5)
    v = torch.randn(2, d)
    p = inject(m.prompt(POS[0]), [1, 3], v, norm=7.0)
    got = witt.compute(p[[1, 3]][0].embed).float()
    assert torch.allclose(got.norm(dim=-1), torch.full((2,), 7.0), atol=1e-4)
    assert torch.allclose(got, v / v.norm(dim=-1, keepdim=True) * 7.0, atol=1e-4)
    q = m.prompt(POS[0])
    before = witt.compute(q[[2]][l].resid_post).float()
    inject(q, [2], v[:1], layer=l, module="resid_post", mode="add", norm="match")
    want = before + v[:1] / v[:1].norm() * before.norm(dim=-1, keepdim=True)
    assert torch.allclose(witt.compute(q[[2]][l].resid_post).float(), want, atol=1e-4)


def test_patchscope_is_set_then_generate(m):
    l = at(m.spec, 0.5)
    src = m.prompt(POS[1])
    gen = patchscope(src[-1][l].resid_post, m.prompt(NEG[0]), layer=l, max_new_tokens=4)
    t = m.prompt(NEG[0])
    t[-1][l].resid_post = witt.compute(src[-1][l].resid_post)
    assert gen.token_ids == t.generate(4).token_ids


# -- edits from recent papers: capping, norm-matched injection, expert steering ---------
def test_clamp_bounds_the_projection_only(m):
    l, d = at(m.spec, 0.5), m.spec.hidden_size
    u = torch.randn(d)
    u /= u.norm()
    clean = witt.compute(m.prompt(POS[0])[:][l].resid_post).float()
    proj = clean @ u
    tau = float(proj.median())
    p = m.prompt(POS[0])
    p[:][l].resid_post.clamp_along_(u, min=tau)
    got = witt.compute(p[:][l].resid_post).float()
    assert torch.allclose(got @ u, proj.clamp(min=tau), atol=1e-3)
    rest = lambda x: x - (x @ u)[:, None] * u            # noqa: E731
    assert torch.allclose(rest(got), rest(clean), atol=1e-3)


def test_add_normed_scales_to_the_state(m):
    l, d = at(m.spec, 0.5), m.spec.hidden_size
    v = torch.randn(d)
    clean = witt.compute(m.prompt(POS[1])[[2, 3]][l].resid_post).float()
    p = m.prompt(POS[1])
    p[[2, 3]][l].resid_post.add_normed_(v, coef=0.5)
    want = clean + 0.5 * clean.norm(dim=-1, keepdim=True) * v / v.norm()
    assert torch.allclose(witt.compute(p[[2, 3]][l].resid_post).float(), want, atol=1e-3)


def test_route_turns_experts_on_and_off(m):
    s = m.spec
    if not s.moe_layers:
        pytest.skip("not a MoE model")
    l = s.moe_layers[len(s.moe_layers) // 2]
    clean = witt.compute(m.prompt(POS[2])[:][l].router_logits).float()
    p = m.prompt(POS[2])
    p[:][l].router_logits.route_(on=[1], off=[0], eps=0.25)
    got, out, base = witt.compute(p[:][l].router_logits, p[:][l].mlp_out, m.prompt(POS[2])[:][l].mlp_out)
    got = got.float()
    assert torch.allclose(got[:, 1], clean.max(-1).values + 0.25, atol=1e-4)
    assert torch.allclose(got[:, 0], clean.min(-1).values - 0.25, atol=1e-4)
    assert torch.allclose(got[:, 2:], clean[:, 2:], atol=1e-4)
    assert not torch.allclose(out.float(), base.float())     # the MoE output follows the routing


# -- probes and model diffing ------------------------------------------------------------
from witt.methods.diffing import activation_difference, lens  # noqa: E402
from witt.methods.probes import auroc, fit_probe, token_rows  # noqa: E402


def test_probe_separates_and_scores_on_the_device(m):
    l = at(m.spec, 0.5)
    # The last two tokens: the prompts share their openings, which no probe separates.
    X, y = token_rows(m, POS + NEG, [1] * 3 + [0] * 3, layer=l, where=slice(-2, None))
    assert X.shape == (12, m.spec.hidden_size) and y.shape == (12,)
    probe = fit_probe(X, y, l2=1e-3, device="cpu")
    assert auroc(probe(X[y == 0]), probe(X[y == 1])) > 0.9          # separable in d >> rows
    got = probe.score_texts(m, POS[:2], layer=l, where=slice(-2, None))
    want = torch.stack([probe(witt.compute(m.prompt(t)[-2:][l].resid_post).float()).mean() for t in POS[:2]])
    assert torch.allclose(got, want, atol=1e-3)
    assert auroc(torch.tensor([0.0, 1.0]), torch.tensor([1.0, 2.0])) == 0.875


def test_activation_difference_of_a_model_with_itself_is_zero(m):
    d = activation_difference(m, m, ["one two three four five six", "a b c d e f g"], layer=1,
                              positions=range(3))
    assert d.vectors.shape == (3, m.spec.hidden_size) and float(d.vectors.abs().max()) == 0.0


def test_lens_is_final_norm_and_unembedding(m):
    v = witt.compute(m.prompt(POS[0])[-1][m.spec.n_layers - 1].resid_post).float()
    top = lens(m, v, top=3)
    want = witt.compute(m.prompt(POS[0])[-1].logits).float().softmax(-1).topk(3)
    assert [round(p, 4) for _, p in top] == [round(float(p), 4) for p in want.values]


# -- reasoning traces ----------------------------------------------------------------------
from witt.methods.reasoning import (receiver_heads, resample, split_sentences,  # noqa: E402
                                    suppression, trace)

QUESTION, COT = "Question: what is 2 + 3? ", "First, take 2. Then add 3. That gives 5.\nSo the answer is 5."


def test_split_sentences_and_trace_spans(m):
    assert [COT[a:b] for a, b in split_sentences(COT)] == [
        "First, take 2.", "Then add 3.", "That gives 5.", "So the answer is 5."]
    tr = trace(m, QUESTION, COT)
    assert tr.sentences[0] == "First, take 2." and len(tr.spans) == 4
    assert tr.spans[0].start == tr.prompt_len and tr.spans[-1].stop == len(tr.ids)
    assert all(a.stop <= b.start for a, b in zip(tr.spans, tr.spans[1:]))


def test_resample_from_every_boundary(m):
    tr = trace(m, QUESTION, COT)
    rs = resample(m, tr, lambda text: text[:1] or None, rollouts=2, max_new_tokens=3, temperature=1.0)
    assert len(rs.answers) == len(tr.spans) + 1 and all(len(a) == 2 for a in rs.answers)
    assert rs.importance().shape == (len(tr.spans),) and (rs.importance() >= 0).all()
    assert rs.importance(correct=rs.answers[-1][0]).shape == (len(tr.spans),)


def test_suppression_is_kl_after_masking_a_sentence(m):
    if m.spec.attn_layers is not None and len(m.spec.attn_layers) < m.spec.n_layers:
        pytest.skip("hybrid attention: suppression covers the softmax layers only")
    tr = trace(m, QUESTION, COT)
    M = suppression(m, tr)
    S = len(tr.spans)
    assert M.shape == (S, S) and torch.equal(M.triu(), torch.zeros(S, S)) and (M >= -1e-6).all()
    j, i = 0, 2
    sj, si = tr.spans[j], tr.spans[i]
    p = m.prompt(tr.ids)
    p[sj.stop:][:].attn_pattern.block_(range(sj.start, sj.stop))
    a = witt.compute(m.prompt(tr.ids)[si.start:si.stop].logits).float().log_softmax(-1)
    b = witt.compute(p[si.start:si.stop].logits).float().log_softmax(-1)
    assert abs(float((a.exp() * (a - b)).sum(-1).mean()) - float(M[i, j])) < 1e-4


def test_receiver_heads_ranked_by_kurtosis(m):
    if m.spec.attn_layers is not None and len(m.spec.attn_layers) < m.spec.n_layers:
        pytest.skip("hybrid attention")
    long_cot = " ".join(f"Step {k}: add {k}." for k in range(8))
    heads = receiver_heads(m, trace(m, QUESTION, long_cot), top=5, layers=[0, 1])
    assert len(heads) == 5 and all(a[2] >= b[2] for a, b in zip(heads, heads[1:]))


def test_activation_patching_prompts_of_different_lengths(m):
    c, k = m.prompt("The Louvre is in the city of"), m.prompt("The famous old Colosseum is in the city of")
    assert len(c) != len(k)
    l = at(m.spec, 0.5)
    res = activation_patching(m, c, k, metric, layers=[l], tokens=[-1, (1, 3)])
    v = m.prompt(k.token_ids)
    v[-1][l].resid_post = c[-1][l].resid_post
    w = m.prompt(k.token_ids)
    w[3][l].resid_post = c[1][l].resid_post
    a, b = witt.compute(metric(v), metric(w))
    assert abs(float(res.patched[0, 0]) - float(a)) < 1e-4 and abs(float(res.patched[1, 0]) - float(b)) < 1e-4
    with pytest.raises(ValueError, match="tokens="):
        activation_patching(m, c, k, metric)
    with pytest.raises(ValueError, match="ambiguous"):
        activation_patching(m, c, k, metric, tokens=[2])


def test_patching_keeps_a_patched_corrupt_run(m):
    """Causal tracing: the corrupt run is the clean prompt with noise on the
    subject's embeddings. Every variant must be that run (a clone), not a fresh
    prompt of its tokens."""
    c = m.prompt("The Eiffel Tower is in the city of")
    k = c.clone()
    k[1:4][0].embed += 3.0 * torch.randn(m.d_model)
    assert k.version == c.version + 1 and c.version == 0
    l = at(m.spec, 0.5)
    res = activation_patching(m, c, k, metric, layers=[l], tokens=[-1])
    assert abs(res.corrupt - float(witt.compute(metric(k)))) < 1e-4
    v = k.clone()
    v[-1][l].resid_post = c[-1][l].resid_post
    assert abs(float(res.patched[0, 0]) - float(witt.compute(metric(v)))) < 1e-4
    assert v.version == k.version + 1                            # the noise came along


# -- helpers over many items: one batch in memory ----------------------------------------------

def test_dataset_helpers_keep_one_batch(m, tmp_path):
    """Whatever the number of items: a batch's prompts, and what the store kept
    of them, are gone when the next batch runs."""
    import gc
    from witt.methods.diffing import _rows
    from witt.methods.probes import Probe
    texts, l, store = [f"Item number {i} of a small dataset" for i in range(12)], at(m.spec, 0.5), m.executor.store
    probe = Probe(torch.ones(m.d_model), 0.0)
    longest = max(len(m.prompt(t)) for t in texts)
    one = m.d_model * torch.empty(0, dtype=m.dtype).element_size()
    seen, real = [], m.executor.evaluate

    def spy(*args, **kw):
        out = real(*args, **kw)
        seen.append((len(m._live) - alive, store.nbytes - kept))
        return out

    m.executor.evaluate = spy
    try:
        for helper in (lambda: mean_activations(m, texts, where=slice(None), layers=[l], batch=3),
                       lambda: token_rows(m, texts, range(12), layer=l, batch=3),
                       lambda: probe.score_texts(m, texts, layer=l, batch=3),
                       lambda: _rows(m, texts, l, [0, 1], "resid_post", 3),
                       lambda: collect(m, texts, {"h": lambda p: p[:, l].resid_post}, str(tmp_path), batch=3)):
            gc.collect()
            alive, kept = len(m._live), store.nbytes
            del seen[:]
            helper()
            assert len(seen) == 4 and max(n for n, _ in seen) == 3
            assert max(b for _, b in seen) <= 3 * longest * one
    finally:
        m.executor.evaluate = real


def test_a_batch_is_released_before_its_values_are_used(m):
    from witt.methods.batches import per_batch
    alive, mine = len(m._live), m.prompt("The caller's own prompt")
    items = ["One text", mine, [5, 6, 7]]
    for values in per_batch(m, items, 1, lambda p: (p[-1][0].resid_post, len(p))):
        ((h, n),) = values                                   # the structure ``read`` gave, computed
        assert h.shape == (m.d_model,) and isinstance(n, int)
        assert len(m._live) == alive + 1                     # the caller's alone


def test_receiver_heads_reads_as_many_layers_a_run_as_fit(m, monkeypatch):
    if m.spec.attn_layers is not None:
        pytest.skip("hybrid attention: the helper covers the softmax layers only")
    tr = trace(m, QUESTION, " One thing. Then another thing. A third one. And a fourth. The last of them.")
    calls, real, results, runs = [], m._evaluate, [], []
    monkeypatch.setattr(m, "_evaluate", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    for budget in (1, 1 << 30):
        monkeypatch.setattr("witt.methods.batches.AT_ONCE_BYTES", budget)
        del calls[:]
        results.append(receiver_heads(m, tr, min_gap=2, top=6))
        runs.append(len(calls))
    assert runs == [m.n_layers, 1]
    assert [(l, h) for l, h, _ in results[0]] == [(l, h) for l, h, _ in results[1]]
    assert torch.allclose(*(torch.tensor([k for *_, k in r]) for r in results), atol=1e-3)
