"""The examples of docs/guide.md, executed (tiny model, torch engine)."""
import torch
import torch.nn.functional as F

import witt
from conftest import at, random_sae


def test_guide_examples_run(fm):
    m = fm
    s, d = m.spec, m.d_model
    L = m.n_layers
    l, l2 = at(s, 0.3), at(s, 0.6)
    p = m.prompt("The Eiffel Tower is in the city of")
    q = m.prompt("The Colosseum is in the city of")
    v = torch.randn(d)

    # the first page: an activation is a tensor, an edit is in place, inference is generate
    h = p[-1][l2].resid_post
    assert isinstance(h, witt.ActivationRef) and h.shape == (d,)
    assert isinstance(float(h.norm()), float) and isinstance(str(h), str)
    r = m.prompt("The Eiffel Tower is in the city of")
    r[-1][l].resid_post += 4 * v
    assert isinstance(r.generate(4).text, str)

    # 1. addressing
    assert p[3][l]["resid_post"].shape == p[3, l].resid_post.shape == (d,)
    assert p[:, l:l + 2].attn_out.shape == (len(p), 2, d)
    assert p[[2, 7]][-1].final_norm.shape == (2, d)
    loc = p[4][l2]
    assert loc.mlp_out.shape == loc.resid_mid.shape
    la = s.layers_with("attn_z")[0]
    assert p[2][la].attn_z.shape == (s.n_heads, s.head_dim) and p[2][la].attn_z[1].shape == (s.head_dim,)
    assert p[:, la].attn_pattern[:, 1].shape == (len(p), len(p))

    # 2. activations are tensors
    dist = (p[-1][l2].resid_post - q[-1][l2].resid_post).norm()
    cos = torch.cosine_similarity(p[:, l].resid_post, v, dim=-1)
    assert dist.shape == () and cos.shape == (len(p),) and float(dist) >= 0
    a, b = witt.compute(dist, cos)                       # one plan for both
    assert type(a) is torch.Tensor and b.shape == (len(p),)
    norms = torch.stack([p[-1][i].resid_post.norm() for i in range(L)])
    assert norms.cpu().shape == (L,) and torch.allclose(norms.cpu(), p[-1, :].resid_post.norm(dim=-1).cpu(), atol=1e-4)

    # 3. edits
    before = p[-1][l2].resid_post
    x = p[:, l].resid_post
    x += 4 * v                                           # add
    p[3][l].resid_post = q[3][l].resid_post              # set, from another prompt
    p[2][l2].mlp_out *= 0.0                              # scale
    p[2][l2].attn_out.zero_()
    x[1, :8] = 0.0                                       # an index is a narrower place
    x.clamp_(min=-10, max=10)                            # any in-place method
    x[..., 5] = 0.0                                      # one feature, a list of them
    x[..., [5, 9]] *= 2
    x.T[0] = 0.0                                         # through a view
    assert float(x[:, [0, 5]].cpu().abs().max()) == 0.0
    p[:, l2].resid_post.project_out_(torch.randn(2, d))
    p[1][1].mlp_out = p[1][1].mlp_out + v
    assert p.version == 11
    assert not torch.allclose(before.cpu(), p[-1][l2].resid_post.cpu())
    assert (h + v).shape == (d,) and h.add(v).shape == (d,) and p.version == 11   # pure: no edit
    variant = p.clone()
    variant[-1][l].resid_post.zero_()
    assert (p.version, variant.version) == (11, 12)
    p[:, l2].resid_post.clamp_along_(v, min=0.0)
    p[2][1].resid_post.add_normed_(v)

    # 4. generation
    gen = p.generate(6, temperature=0.7, seed=0)
    assert len(gen.token_ids) == 6 and isinstance(gen.text, str) and len(gen.tokens) == 6
    assert gen[:][l2].resid_post.shape == (5, d)
    p[witt.GEN][l].resid_post += v
    p[witt.ALL][l].resid_post += v
    assert gen.logprob().shape == (6,)

    # 4. where it ends; a token at a time
    gen = p.generate(12, stop=True)
    assert 1 <= len(gen.token_ids) <= 12 and len(p.generate(12, stop="</think>").token_ids) <= 12
    q2 = p.step()
    q2[-1][l].resid_post += v
    q2 = q2.step()
    assert len(q2) == len(p) + 2 and len(q2.edits) == len(p.edits) + 1

    # 4. monitoring while it runs
    g = p.generate(8)
    u = torch.randn(d)
    score = g[:][l2].resid_post @ u
    mon = witt.monitor(g, when=None, score=score, top=g[:][-1].logits.topk(5))
    evs = [(ev.step, ev.piece, ev["score"], ev.previous and ev.previous["top"]) for ev in mon]
    assert len(evs) == 7 and mon.values["score"].shape == (7,)
    hits = witt.monitor(g, when=lambda ev: float(ev["score"]) > 0, score=score).run()
    assert all(float(ev["score"]) > 0 for ev in hits)
    g = p.generate(8, stop=True)
    mon = witt.monitor(g, score=lambda g: g[:][l2].resid_post @ u)
    assert len(mon.run()) == len(g.token_ids) - 1 == len(mon.values["score"])
    gg = m.prompts(["The capital of France is", "One"]).generate(8, stop=True)
    mon = witt.monitor(gg, size=lambda g: g[:][l].resid_post.norm(dim=-1))
    mon.run()
    assert [len(x) for x in mon.values["size"]] == [len(i) - 1 for i in gg.token_ids]
    pieces = []
    witt.monitor(p.generate(5)).run(lambda ev: pieces.append(ev.piece))
    assert len(pieces) == 4

    # 5. gradients: PyTorch's
    w = torch.zeros(d, requires_grad=True)
    r = m.prompt("The capital of France is")
    r[:, l].resid_post += w
    loss = -r[-1].logits.log_softmax(-1)[11]
    loss.backward()
    assert w.grad is not None and isinstance(loss.item(), float)
    metric = r[-1].logits[11] - r[-1].logits[12]
    (g_all,) = torch.autograd.grad(metric, r[:, :].resid_post)
    assert g_all.shape == (len(r), L, d)
    act = r[:, l2].resid_post
    act.retain_grad()
    (r[-1].logits[11] - r[-1].logits[12]).backward()
    assert act.grad.shape == (len(r), d)
    opt = torch.optim.Adam([w], lr=1e-2)                 # a training loop is a PyTorch loop
    for _ in range(2):
        loss = -r[-1].logits.log_softmax(-1)[11]         # w is read as it is now
        opt.zero_grad()
        loss.backward()
        opt.step()

    # 6. groups and chats
    grp = m.prompts(["The capital of France is", "The capital of Italy is"])
    assert grp[:][-1][l].resid_post.shape == (2, d)
    grp[:][witt.GEN][l].resid_post += v
    grp[:][-1][l].resid_post = torch.zeros(2, d)
    assert grp[:][-1].logits.topk(5).values.shape == (2, 5)
    if getattr(m.tokenizer, "chat_template", None):      # 6. a conversation
        c = m.chat([{"role": "user", "content": "Is Canberra the capital?"}])
        assert c[c.user[0]][l].resid_post.shape == (len(c.user[0]), d) and c[c.user[0][-1]][l].resid_post.shape == (d,)
        c[c.user[0]][l].resid_post *= 0.5
        g = c.generate(10, stop=True)
        c = c.add_assistant(g).add_user("Sure?").add_assistant("Yes.", reasoning_content="It is.")
        a = c.assistant[-1]
        assert c[a.reasoning][l].resid_post.shape == (len(a.reasoning), d)
        c = c.add_user("And of Peru?")
        assert c.assistant[-1].reasoning is None and len(c.edits) == 1
        assert c.add_system("Be brief.").add({"role": "user", "content": "Go on."}).token_ids

    # 7. moving less data
    basis = torch.linalg.qr(torch.randn(d, 4))[0].T
    assert (p[:, l].resid_post @ basis.T).shape == (len(p), 4)
    assert F.linear(p[:, l].resid_post, basis).shape == (len(p), 4)
    assert p[-1].logits[[5, 6]].shape == (2,)
    lp = p[:-1].logits.log_softmax(-1)[..., [5, 6]]
    assert lp.shape == (len(p) - 1, 2) and p.logprob().shape == (len(p) - 1,)
    vals, ids = p[-1].logits.topk(10)
    assert ids.shape == (10,) and p[-1].logits.argmax(-1).shape == ()
    lens = p[:, :].resid_post.lens()
    assert lens.shape == (len(p), L, m.vocab_size) and lens.topk(5).indices.shape == (len(p), L, 5)
    sae = random_sae(d, torch.Generator().manual_seed(0))
    assert sae.encode(p[:, l].resid_post)[..., [3, 7]].shape == (len(p), 2)
    p[:, l].resid_post.set_features_(sae, [3], 8.0)
    p[:, l].resid_post.scale_features_(sae, [7], 0.0)
