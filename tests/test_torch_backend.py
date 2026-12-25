"""The torch backend: the oracle's semantics, batched, out of place and differentiable.

Runs on CPU with the tiny checkpoints (fp32), so it needs no GPU.
"""
import pytest
import torch

from conftest import at, encode, everywhere, fp32_close, random_sae
from witt import lowrank
from witt.backends.base import BackendError, BackendRequest
from witt.ir import Sampling
from witt.transforms import Transform
from witt.wire import Positions, WireOp, WireProgram, WireRead

PROMPT = "The capital of Australia is Canberra, and the capital of New Zealand is"


def run(backend, ids, program=None, n=0):
    return backend.execute([BackendRequest(ids, program or WireProgram(), max_new_tokens=n)])[0]


def some_features(spec, g):
    """A ``put``: numbers at a fifth of the features, NaN at the others (left alone)."""
    v = torch.randn(spec.hidden_size, generator=g)
    return v.masked_fill(torch.rand(spec.hidden_size, generator=g) > 0.2, float("nan"))


def edits(spec, P, g):
    """One op of every kind, including stream edits that the torch backend folds
    into a component (resid_mid)."""
    direction = torch.randn(spec.hidden_size, generator=g)
    ops = [
        WireOp(0, "embed", Positions.list([1]), "add", value=torch.randn(spec.hidden_size, generator=g)),
        WireOp(at(spec, 0.2), "resid_mid", Positions.range(1, 4), "set",
               value=torch.randn(3, spec.hidden_size, generator=g)),
        WireOp(at(spec, 0.3), "resid_mid", Positions.range(0, P), "project_out",
               value=direction / direction.norm()),
        WireOp(at(spec, 0.4), "resid_mid", Positions.list([2, 5]), "scale", scale=0.5),
        WireOp(at(spec, 0.4), "attn_out", Positions.range(0, P), "add",
               value=torch.randn(spec.hidden_size, generator=g)),
        WireOp(at(spec, 0.6), "resid_post", Positions.list([P - 1]), "set",
               value=torch.randn(spec.hidden_size, generator=g) * 3),
        WireOp(at(spec, 0.7), "mlp_out", Positions.range(0, P), "scale", scale=0.0),
        WireOp(at(spec, 0.35), "resid_post", Positions.range(1, P), "mul",
               value=torch.rand(P - 1, spec.hidden_size, generator=g) * 2),
        WireOp(at(spec, 0.55), "resid_mid", Positions.range(0, P), "put", value=some_features(spec, g)),
        WireOp(at(spec, 0.65), "mlp_out", Positions.list([0, 4]), "put", value=some_features(spec, g)),
    ]
    sae = random_sae(spec.hidden_size, g)
    d = spec.hidden_size
    ops += [WireOp(at(spec, 0.45), "resid_mid", Positions.range(1, P), "lowrank",
                   value=lowrank.pack(torch.randn(d, 3, generator=g) / d ** 0.5,
                                      torch.randn(3, generator=g), torch.randn(3, d, generator=g) * 0.1)),
            WireOp(at(spec, 0.5), "resid_post", Positions.range(0, P), "feature_set",
                   value=sae.editor([1, 5, 9], 4.0)),
            WireOp(at(spec, 0.8), "mlp_out", Positions.range(1, P), "feature_scale",
                   value=sae.editor([0, 2], [0.0, 3.0]))]
    for module in ("attn_z", "mlp_act", "router_logits"):
        layer = next((l for l in range(spec.n_layers) if spec.missing(l, module) is None), None)
        if layer is not None:
            ops.append(WireOp(layer, module, Positions.list([3]), "add",
                              value=torch.randn(spec.feature_dim(module), generator=g)))
    return ops


@pytest.mark.parametrize("edited", [False, True])
def test_matches_oracle_at_every_site(torch32, oracle, tokenizer, edited):
    ids = encode(tokenizer, PROMPT)
    spec, P = torch32.spec, len(ids)
    ops = edits(spec, P, torch.Generator().manual_seed(0)) if edited else []
    prog = WireProgram(ops=ops, reads=everywhere(spec, Positions.range(0, P)))
    a, b = run(torch32, ids, prog), run(oracle, ids, prog)
    assert set(a.result.reads) == set(b.result.reads)
    for name in b.result.reads:
        assert torch.equal(a.result.positions(name), b.result.positions(name)), name
        assert fp32_close(a.result[name], b.result[name]), name


def test_generation_matches_oracle(torch32, oracle, tokenizer):
    ids = encode(tokenizer, "Once upon a time")
    spec = torch32.spec
    prog = WireProgram(
        ops=[WireOp(at(spec, 0.5), "resid_post", Positions.range(len(ids), None), "add",
                    value=torch.randn(spec.hidden_size, generator=torch.Generator().manual_seed(1)) * 5)],
        reads=[WireRead("r", at(spec, 0.5), "resid_post", Positions.range(0, None))])
    a, b = run(torch32, ids, prog, n=6), run(oracle, ids, prog, n=6)
    assert a.output_ids == b.output_ids
    assert torch.equal(a.result.positions("r"), b.result.positions("r"))
    assert fp32_close(a.result["r"], b.result["r"])


def test_padded_batch_equals_single_requests(torch32, tokenizer):
    spec = torch32.spec
    texts = ["Hi", "The capital of France is", "One two three four five six seven eight nine"]
    reqs = []
    for i, t in enumerate(texts):
        ids = encode(tokenizer, t)
        reqs.append(BackendRequest(ids, WireProgram(
            ops=[WireOp(at(spec, 0.3), "resid_post", Positions.list([len(ids) - 1]), "add",
                        value=torch.full((spec.hidden_size,), float(i)))],
            reads=[WireRead("r", at(spec, 0.6), "resid_post", Positions.range(0, None)),
                   WireRead("lp", spec.n_layers - 1, "logits", Positions.range(0, None),
                            transform=Transform.next_logprob())]),
            max_new_tokens=i + 1))
    together = torch32.execute(reqs)
    for req, got in zip(reqs, together):
        alone = torch32.execute([req])[0]
        assert got.output_ids == alone.output_ids
        for name in ("r", "lp"):
            assert torch.equal(got.result.positions(name), alone.result.positions(name))
            assert fp32_close(got.result[name], alone.result[name]), name


def test_logits_site_and_transforms(torch32, tokenizer):
    ids = encode(tokenizer, PROMPT)
    spec, P, last = torch32.spec, len(ids), torch32.spec.n_layers - 1
    every = Positions.range(0, P)
    g = torch.Generator().manual_seed(2)
    basis = torch.linalg.qr(torch.randn(spec.hidden_size, 3, generator=g))[0].T
    toks = [5, 17, 1000]
    res = run(torch32, ids, WireProgram(reads=[
        WireRead("logits", last, "logits", every),
        WireRead("lp", last, "logits", every, transform=Transform.logprob(toks)),
        WireRead("next", last, "logits", every, transform=Transform.next_logprob()),
        WireRead("gather", last, "logits", every, transform=Transform.gather(toks)),
        WireRead("h", 2, "resid_post", every),
        WireRead("proj", 2, "resid_post", every, transform=Transform.project(basis))])).result
    with torch.no_grad():
        ref = torch32.model(torch.tensor([ids], device=torch32.device)).logits[0].float().cpu()
    assert torch.allclose(res["logits"], ref, atol=1e-4)
    logp = torch.log_softmax(ref, -1)
    assert torch.allclose(res["lp"], logp[:, toks], atol=1e-4)
    assert torch.allclose(res["gather"], ref[:, toks], atol=1e-4)
    want = logp[torch.arange(P - 1), torch.tensor(ids[1:])]
    assert torch.allclose(res["next"][:-1, 0], want, atol=1e-4)
    assert torch.isnan(res["next"][-1, 0])               # nothing follows the last prompt token
    assert torch.allclose(res["proj"], res["h"] @ basis.T, atol=1e-4)


def test_next_logprob_during_generation_scores_the_sampled_tokens(torch32, tokenizer):
    ids = encode(tokenizer, "Once upon a time")
    last = torch32.spec.n_layers - 1
    res = run(torch32, ids, WireProgram(reads=[
        WireRead("next", last, "logits", Positions.range(len(ids) - 1, None),
                 transform=Transform.next_logprob()),
        WireRead("logits", last, "logits", Positions.range(len(ids) - 1, None))]), n=5)
    logp = torch.log_softmax(res.result["logits"].float(), -1)
    want = logp[torch.arange(5), torch.tensor(res.output_ids)]
    # The backend's log_softmax runs on its device: on a GPU, over a 151k
    # vocabulary, it differs from the CPU's by ~2e-5.
    assert torch.allclose(res.result["next"][:, 0], want, atol=2e-4)
    # Replay: the same tokens teacher-forced give the same log-probabilities.
    full = ids + res.output_ids
    replay = run(torch32, full, WireProgram(reads=[WireRead(
        "next", last, "logits", Positions.range(len(ids) - 1, len(full) - 1),
        transform=Transform.next_logprob())])).result["next"]
    assert torch.allclose(replay[:, 0], res.result["next"][:, 0], atol=1e-4)


def test_gradient_of_an_edit_value_matches_finite_differences(torch32, tokenizer):
    ids = encode(tokenizer, PROMPT)
    spec, last = torch32.spec, torch32.spec.n_layers - 1
    l = at(spec, 0.4)
    v = (torch.randn(spec.hidden_size, generator=torch.Generator().manual_seed(3)) * 0.1).double()

    def loss_of(vec):
        prog = WireProgram(ops=[WireOp(l, "resid_post", Positions.range(0, len(ids)), "add", value=vec)],
                           reads=[WireRead("lp", last, "logits", Positions.list([len(ids) - 1]),
                                           transform=Transform.logprob([42]))])
        return run(torch32, ids, prog).result["lp"].sum()

    vg = v.float().clone().requires_grad_(True)
    loss = loss_of(vg)
    assert loss.requires_grad
    loss.backward()
    direction = torch.randn(spec.hidden_size, generator=torch.Generator().manual_seed(4))
    direction /= direction.norm()
    eps = 1e-2
    with torch.no_grad():
        fd = (loss_of((v + eps * direction).float()) - loss_of((v - eps * direction).float())) / (2 * eps)
    assert abs(float(vg.grad @ direction) - float(fd)) < 1e-3 * max(1.0, abs(float(fd)))


def test_probe_gradient_is_the_gradient_wrt_the_activation(torch32, tokenizer):
    """Attribution: d metric / d resid_post through a probe equals the derivative
    taken by perturbing the activation itself."""
    ids = encode(tokenizer, PROMPT)
    spec, last, P = torch32.spec, torch32.spec.n_layers - 1, len(ids)
    l = at(spec, 0.4)
    metric = WireRead("m", last, "logits", Positions.list([P - 1]), transform=Transform.logprob([7, 8]))
    res = run(torch32, ids, WireProgram(reads=[
        WireRead("h", l, "resid_post", Positions.list([2, 4]), grad=True), metric])).result
    m = res["m"][0, 0] - res["m"][0, 1]
    (g,) = torch.autograd.grad(m, [res.probes["h"]])
    g = g.cpu()
    assert g.shape == (2, spec.hidden_size)
    direction = torch.randn(spec.hidden_size, generator=torch.Generator().manual_seed(5))
    direction /= direction.norm()
    eps = 1e-2

    def metric_with(delta):
        out = run(torch32, ids, WireProgram(
            ops=[WireOp(l, "resid_post", Positions.list([4]), "add", value=delta)],
            reads=[metric])).result["m"]
        return out[0, 0] - out[0, 1]

    with torch.no_grad():
        fd = (metric_with(eps * direction) - metric_with(-eps * direction)) / (2 * eps)
    assert abs(float(g[1] @ direction) - float(fd)) < 1e-3 * max(1.0, abs(float(fd)))


def test_differentiable_requests_cannot_generate(torch32, tokenizer):
    ids = encode(tokenizer, "Hello")
    v = torch.zeros(torch32.spec.hidden_size, requires_grad=True)
    prog = WireProgram(ops=[WireOp(0, "resid_post", Positions.range(0, None), "add", value=v)])
    with pytest.raises(BackendError, match="replay"):
        run(torch32, ids, prog, n=2)


def test_checkpointed_layers_give_the_same_gradients(torch32, tokenizer):
    """Recomputed layers re-apply edits, reuse probes and do not record reads twice."""
    ids = encode(tokenizer, PROMPT)
    spec, P, last = torch32.spec, len(ids), torch32.spec.n_layers - 1
    g = torch.Generator().manual_seed(11)
    l1, l2 = at(spec, 0.3), at(spec, 0.6)
    basis = torch.linalg.qr(torch.randn(spec.hidden_size, 3, generator=g))[0].T.contiguous()
    sae = random_sae(spec.hidden_size, g)
    inner = next((l for l in range(spec.n_layers) if spec.missing(l, "mlp_act") is None), None)

    def gradients(checkpoint):
        vals = {k: (torch.randn(spec.hidden_size, generator=torch.Generator().manual_seed(i)) * 0.3
                    ).requires_grad_(True) for i, k in enumerate(("attn", "mid", "post"))}
        ops = [WireOp(l1, "attn_out", Positions.range(0, P), "add", value=vals["attn"]),
               WireOp(l1, "resid_mid", Positions.range(1, P), "add", value=vals["mid"]),
               WireOp(l2, "resid_post", Positions.list([2, P - 1]), "add", value=vals["post"]),
               WireOp(l2, "resid_mid", Positions.range(0, P), "feature_set", value=sae.editor([1, 2], 2.0))]
        reads = [WireRead("pa", l1, "attn_out", Positions.list([1, 3]), grad=True),
                 WireRead("pm", l2, "resid_mid", Positions.list([P - 1]), grad=True),
                 WireRead("proj", l2, "mlp_out", Positions.range(0, P), transform=Transform.project(basis)),
                 WireRead("lp", last, "logits", Positions.list([P - 1]), transform=Transform.logprob([5, 9]))]
        if inner is not None:
            reads.append(WireRead("pi", inner, "mlp_act", Positions.list([2]), grad=True))
        torch32.checkpoint = checkpoint
        try:
            res = run(torch32, ids, WireProgram(ops=ops, reads=reads)).result
        finally:
            torch32.checkpoint = "auto"
        assert res.positions("proj").tolist() == list(range(P))      # recorded once
        loss = res["lp"].sum() + (res["proj"] ** 2).mean()
        wrt = list(vals.values()) + list(res.probes.values())
        return [x.detach() for x in torch.autograd.grad(loss, wrt)]

    calls = []
    real = torch32._recompute
    torch32._recompute = lambda f: (calls.append(1), real(f))[1]
    try:
        with_ckpt = gradients(True)
    finally:
        del torch32._recompute
    assert calls, "no layer was recomputed"
    for a, b in zip(with_ckpt, gradients(False)):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4), float((a - b).abs().max())


def test_lens_runs_in_chunks_with_the_same_result(torch32, tokenizer, monkeypatch):
    from witt import transforms
    ids = encode(tokenizer, PROMPT)
    spec, P = torch32.spec, len(ids)
    reads = [WireRead("lp", at(spec, 0.5), "resid_post", Positions.range(0, P),
                      transform=Transform.lens(then=Transform.logprob([3, 4]))),
             WireRead("top", at(spec, 0.5), "resid_mid", Positions.range(0, P),
                      transform=Transform.lens(then=Transform.topk(2))),
             WireRead("next", at(spec, 0.7), "resid_post", Positions.range(0, P),
                      transform=Transform.lens(then=Transform.next_logprob()))]
    whole = run(torch32, ids, WireProgram(reads=reads)).result
    monkeypatch.setattr(transforms, "LENS_CHUNK", 3)
    chunked = run(torch32, ids, WireProgram(reads=reads)).result
    for name in ("lp", "top"):
        assert torch.allclose(whole[name], chunked[name], atol=1e-5), name
    assert whole["top"].shape == (P, 4)
    a, b = whole["next"][:-1], chunked["next"][:-1]
    assert torch.allclose(a, b, atol=1e-5) and torch.isnan(chunked["next"][-1]).all()


def _attention_layer(spec):
    return next(l for l in range(spec.n_layers) if spec.missing(l, "attn_pattern") is None)


def _reference_pattern(backend, ids, layer):
    """transformers' own eager attention weights at one layer, one request: (P, H, P)."""
    from witt.core import arch
    model, found = backend.model, arch.find(backend.model, backend.layers[layer],
                                            backend.layout.sites["attn_pattern"])
    out = []
    h = found[1].register_forward_hook(lambda mod, a, o: out.append(o[1]))
    current = model.config._attn_implementation
    model.set_attn_implementation("eager")
    try:
        with torch.no_grad():
            model(torch.tensor([ids], device=backend.device))
    finally:
        model.set_attn_implementation(current)
        h.remove()
    return out[0][0].transpose(0, 1).cpu()


def test_attention_patterns_match_transformers_in_a_padded_batch(torch32, tokenizer):
    spec = torch32.spec
    l, H = _attention_layer(spec), spec.n_heads
    batch = [encode(tokenizer, PROMPT), encode(tokenizer, "Hello there")]
    res = torch32.execute([BackendRequest(ids, WireProgram(reads=[
        WireRead("pat", l, "attn_pattern", Positions.range(0, len(ids)))])) for ids in batch])
    for ids, r in zip(batch, res):
        P = len(ids)
        got = r.result["pat"].view(P, H, P).cpu()
        assert torch.allclose(got, _reference_pattern(torch32, ids, l), atol=1e-5)
        assert float(got.transpose(0, 1).triu(1).abs().max()) == 0.0        # causal


def test_attention_patterns_during_generation(torch32, tokenizer):
    """A decode row covers every key the run computes: the keys so far, then zeros."""
    ids = encode(tokenizer, PROMPT)
    spec, P, n = torch32.spec, len(ids), 4
    l, H = _attention_layer(spec), spec.n_heads
    out = run(torch32, ids, WireProgram(reads=[
        WireRead("pat", l, "attn_pattern", Positions.range(0, None))]), n=n)
    K = P + n - 1
    got = out.result["pat"].view(K, H, K).cpu()
    want = _reference_pattern(torch32, ids + out.output_ids, l)[:K, :, :K]
    assert torch.allclose(got, want, atol=1e-5)


def test_lowrank_gradients_equal_those_of_the_explicit_change(torch32, tokenizer):
    """x + (x·A + b)·B, differentiated in A, b, B: the same as adding the change
    computed by hand from the unedited activation."""
    ids = encode(tokenizer, PROMPT)
    spec, P, last = torch32.spec, len(ids), torch32.spec.n_layers - 1
    l, d, g = at(spec, 0.5), spec.hidden_size, torch.Generator().manual_seed(12)
    params = [torch.randn(d, 4, generator=g) / d ** 0.5, torch.randn(4, generator=g),
              torch.randn(4, d, generator=g) * 0.1]
    loss_read = WireRead("lp", last, "logits", Positions.list([P - 1]), transform=Transform.logprob([3, 7]))
    x = run(torch32, ids, WireProgram(reads=[WireRead("x", l, "resid_post", Positions.range(0, P))])).result["x"]

    def grads(make_op):
        ps = [t.clone().requires_grad_(True) for t in params]
        res = run(torch32, ids, WireProgram(ops=[make_op(*ps)], reads=[loss_read])).result
        return torch.autograd.grad(res["lp"].sum(), ps)

    via_op = grads(lambda a, b, B: WireOp(l, "resid_post", Positions.range(0, P), "lowrank",
                                          value=lowrank.pack(a, b, B)))
    by_hand = grads(lambda a, b, B: WireOp(l, "resid_post", Positions.range(0, P), "add",
                                           value=(x.float() @ a + b) @ B))
    for u, w in zip(via_op, by_hand):
        assert torch.allclose(u, w, atol=1e-5, rtol=1e-4), float((u - w).abs().max())


def test_results_are_ordinary_tensors(torch32, tokenizer):
    """Forwards without gradients run in inference mode, but what they return can
    be saved for backward by later differentiable work."""
    ids = encode(tokenizer, PROMPT)
    res = run(torch32, ids, WireProgram(reads=[WireRead("x", 1, "resid_post", Positions.range(0, 3))]),
              n=2).result
    assert not res["x"].is_inference() and not res.positions("x").is_inference()


def test_top_k_and_top_p_restrict_sampling(torch32, tokenizer):
    ids = encode(tokenizer, PROMPT)
    P, n, last = len(ids), 6, torch32.spec.n_layers - 1

    def sample(**kw):
        return torch32.execute([BackendRequest(ids, WireProgram(), max_new_tokens=n,
                                               sampling=Sampling(1.0, **kw))])[0].output_ids

    greedy = run(torch32, ids, n=n).output_ids
    assert sample(top_k=1) == greedy and sample(top_p=1e-6) == greedy
    toks = sample(top_k=3)
    top3 = run(torch32, ids + toks[:-1], WireProgram(reads=[WireRead(
        "t", last, "logits", Positions.range(P - 1, P + n - 1), transform=Transform.topk(3))])).result["t"]
    for t, row in zip(toks, top3[:, 3:].long().tolist()):
        assert t in row


def test_attention_knockout_renormalizes_over_the_keys_left(torch32, tokenizer):
    """Blocking key 0 for head h: h's attention to it is zero, the rest of its row
    is the unblocked row renormalized, other heads at that layer are untouched
    (their queries see the same inputs: the block is in this layer only)."""
    ids = encode(tokenizer, PROMPT)
    spec, P = torch32.spec, len(ids)
    l, H, h = _attention_layer(spec), spec.n_heads, 1
    mask = torch.zeros(H, 1)
    mask[h, 0] = 1.0                                  # by head and key position
    read = [WireRead("pat", l, "attn_pattern", Positions.range(0, P))]
    block = WireOp(l, "attn_pattern", Positions.range(1, P), "block", value=mask)
    clean = run(torch32, ids, WireProgram(reads=read)).result["pat"].view(P, H, P).cpu()
    cut = run(torch32, ids, WireProgram(ops=[block], reads=read)).result["pat"].view(P, H, P).cpu()
    assert float(cut[1:, h, 0].abs().max()) == 0.0
    # Removing key 0 from the softmax scales the others by 1 / (1 − w0), with or
    # without an attention sink in the denominator.
    want = clean[1:, h, 1:] / (1 - clean[1:, h, :1])
    assert torch.allclose(cut[1:, h, 1:], want, atol=1e-5)
    others = [g for g in range(H) if g != h]
    assert torch.allclose(cut[:, others], clean[:, others], atol=1e-6)
    assert torch.equal(cut[0], clean[0])                             # query 0 was not blocked


def test_attention_knockout_must_leave_a_key(torch32, tokenizer):
    ids = encode(tokenizer, PROMPT)
    spec, P = torch32.spec, len(ids)
    l = _attention_layer(spec)
    everything = WireOp(l, "attn_pattern", Positions.range(0, P), "block", value=torch.ones(spec.n_heads, P))
    with pytest.raises(BackendError, match="no key"):
        run(torch32, ids, WireProgram(ops=[everything]))


def test_reads_sharing_a_transform_run_once_per_site_with_the_same_results(torch32, tokenizer):
    """Requests reading one site through the same transform share one call;
    each still gets exactly its own rows."""
    a, b = encode(tokenizer, PROMPT), encode(tokenizer, "Hello there, general")
    spec = torch32.spec
    l, last = at(spec, 0.5), spec.n_layers - 1
    lens = Transform.lens(then=Transform.topk(3))
    lp = Transform.logprob([5, 7])

    def prog(P):
        return WireProgram(reads=[WireRead("lens", l, "resid_post", Positions.range(0, P), transform=lens),
                                  WireRead("lp", last, "logits", Positions.range(0, P), transform=lp)])

    together = torch32.execute([BackendRequest(ids, prog(len(ids))) for ids in (a, b)])
    for ids, got in zip((a, b), together):
        alone = run(torch32, ids, prog(len(ids))).result
        for name in ("lens", "lp"):
            assert fp32_close(got.result[name], alone[name]), name


def test_logits_reductions_in_checkpointed_chunks_keep_values_and_gradients(torch32, tokenizer, monkeypatch):
    from witt import transforms
    ids = encode(tokenizer, PROMPT)
    spec, P, last = torch32.spec, len(ids), torch32.spec.n_layers - 1
    l = at(spec, 0.4)

    def grads():
        v = torch.zeros(spec.hidden_size, requires_grad=True)
        res = run(torch32, ids, WireProgram(
            ops=[WireOp(l, "resid_post", Positions.range(0, P), "add", value=v)],
            reads=[WireRead("next", last, "logits", Positions.range(0, P - 1),
                            transform=Transform.next_logprob())])).result
        (g,) = torch.autograd.grad(res["next"].sum(), [v])
        return res["next"].detach(), g

    whole = grads()
    monkeypatch.setattr(transforms, "LENS_CHUNK", 2)
    chunked = grads()
    assert torch.allclose(whole[0], chunked[0], atol=1e-5)
    assert torch.allclose(whole[1], chunked[1], atol=1e-5, rtol=1e-4)


def test_latent_feedback_feeds_the_previous_state_and_matches_the_oracle(torch32, oracle, tokenizer):
    """embed[p] = final_norm[p − 1] for the first k generated inputs."""
    ids = encode(tokenizer, PROMPT)
    spec, P, k, n = torch32.spec, len(ids), 3, 6
    last = spec.n_layers - 1
    prog = WireProgram(
        ops=[WireOp(0, "embed", Positions.range(P, P + k), "feedback", source=(last, "final_norm"))],
        reads=[WireRead("in", 0, "embed", Positions.range(P - 1, P + k)),
               WireRead("src", last, "final_norm", Positions.range(P - 1, P + k)),
               WireRead("post", at(spec, 0.5), "resid_post", Positions.range(0, None))])
    a, b = run(torch32, ids, prog, n=n), run(oracle, ids, prog, n=n)
    fed, src = a.result["in"], a.result["src"]
    assert torch.equal(fed[1:], src[:-1])                    # each input is the state one back
    assert not torch.equal(fed[0], src[0])                   # the last prompt token is its own
    assert a.output_ids == b.output_ids
    assert fp32_close(a.result["post"], b.result["post"])


def test_feedback_inside_a_prefill_runs_in_sequence(torch32, tokenizer):
    """Replaying a latent generation as one prefill with its feedback live: the
    fed positions run one at a time and reproduce the generation's states."""
    ids = encode(tokenizer, PROMPT)
    spec, P, k, n = torch32.spec, len(ids), 3, 6
    last, l = spec.n_layers - 1, at(spec, 0.5)
    fb = WireOp(0, "embed", Positions.range(P, P + k), "feedback", source=(last, "final_norm"))
    reads = [WireRead("post", l, "resid_post", Positions.range(0, P + n - 1))]
    gen = run(torch32, ids, WireProgram(ops=[fb], reads=reads), n=n)
    full = ids + gen.output_ids[:-1]
    other = encode(tokenizer, "Hi")                                   # a padded neighbour
    res = torch32.execute([BackendRequest(full, WireProgram(ops=[fb], reads=reads)),
                           BackendRequest(other, WireProgram(reads=[WireRead(
                               "post", l, "resid_post", Positions.range(0, len(other)))]))])
    assert fp32_close(res[0].result["post"], gen.result["post"])
    alone = run(torch32, other, WireProgram(reads=[WireRead("post", l, "resid_post",
                                                            Positions.range(0, len(other)))]))
    assert fp32_close(res[1].result["post"], alone.result["post"])


def test_knockout_and_patterns_in_a_padded_batch_match_them_alone(fm):
    """Left padding shifts a short prompt's keys: a knockout and a pattern read
    must address its own key columns (key_offset), whatever it is batched with."""
    import witt
    l = fm.spec.layers_with("attn_pattern")[0]

    def run(batched: bool):
        p = fm.prompt("The Eiffel Tower is in")
        p[-1, l].attn_pattern[0].block_([0, 1])
        want = [p[-1].logits, p[-1, l].attn_pattern]
        if batched:
            q = fm.prompt("A much longer prompt, so that the first one is padded on the left")
            want.append(q[-1].logits)
        return witt.compute(*want)[:2]

    alone, together = run(False), run(True)
    assert torch.allclose(alone[0], together[0], atol=1e-4)
    assert torch.allclose(alone[1], together[1], atol=1e-5)
    assert float(alone[1][0, :2].abs().max()) == 0.0            # head 0's keys 0, 1: blocked


def test_a_model_that_caps_attention_logits_runs_in_eager_attention(torch32):
    """Gemma 2 caps its attention logits; fused kernels skip the cap, so the
    backend runs such a model as it is defined unless told otherwise."""
    cfg = torch32.model.config
    if getattr(cfg.get_text_config(), "attn_logit_softcapping", None):
        assert cfg._attn_implementation == "eager"
