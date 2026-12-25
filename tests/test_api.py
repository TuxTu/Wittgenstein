"""The public API's conventions, as a new user meets them: what `compute`
takes and returns, where mistakes are reported, PyTorch's own gradient
interface, and the model's helpers. Each test is one rule a user can rely on
(docs/guide.md). What makes an activation a tensor is in test_tensor.py."""
import json

import pytest
import torch

import witt
from conftest import at


def prompt(fm):
    return fm.prompt("The Eiffel Tower is in the city of")


def test_compute_mirrors_tuples_lists_and_dicts(fm):
    p, l = prompt(fm), at(fm.spec, 0.5)
    h, n = p[-1][l].resid_post, p[:, l].resid_post.norm(dim=-1)
    one = witt.compute(h)
    assert type(one) is torch.Tensor and one.shape == (fm.d_model,)
    a, b = witt.compute(h, n)                                    # several: a list
    pair = witt.compute((h, n))
    assert isinstance(pair, tuple) and torch.equal(pair[0], a) and torch.equal(pair[1], b)
    d = witt.compute({"h": h, "rest": [n, (h,)], "plain": 3})
    assert torch.equal(d["h"], a) and torch.equal(d["rest"][0], b) and torch.equal(d["rest"][1][0], a)
    assert d["plain"] == 3                                       # what is not lazy passes through
    assert fm.last.plan is not None                              # all of it was one plan
    assert witt.compute(torch.ones(2)).tolist() == [1.0, 1.0]    # nothing lazy: nothing to do


def test_topk_is_one_pair_on_activations_and_on_values(fm):
    p = prompt(fm)
    lens = p[-1][:].resid_post.lens()
    v, i = witt.compute(lens.topk(3))                            # the pair, passed whole
    v2, i2 = witt.compute(*lens.topk(3))                         # or unpacked
    assert torch.equal(i, i2) and v.shape == (fm.n_layers, 3) and i.dtype == torch.long
    probs = p[-1].logits.softmax(-1)
    top = probs.topk(3)                                          # a computed value's topk: the same
    pv, pi = top
    assert top.values is pv and top.indices is pi and pv.shape == (3,)
    z = witt.compute(p[-1].logits)
    got = witt.compute(top)
    assert torch.equal(got.indices, z.softmax(-1).topk(3).indices)
    mx, arg = p[:, 1].resid_post.max(dim=-1)                     # every multi-result op unpacks
    assert mx.shape == (len(p),) and arg.shape == (len(p),)
    x = witt.compute(p[:, 1].resid_post)
    assert torch.equal(witt.compute(arg), x.argmax(-1)) and torch.allclose(witt.compute(mx), x.max(-1).values)


def test_generations_are_sampled_together(fm):
    p, q = prompt(fm), fm.prompt("The Colosseum is in the city of")
    g, h = p.generate(4), q.generate(3)
    a, b = witt.compute(g, h)
    assert a.tolist() == g.token_ids and b.tolist() == h.token_ids and len(b) == 3
    assert str(g) == g.text and len(g.tokens) == 4                # tokens as text


def test_edit_shape_errors_at_the_line_that_writes_them(fm):
    p = prompt(fm)
    with pytest.raises(ValueError, match="does not broadcast"):
        p[-1][1].resid_post = torch.zeros(3)
    with pytest.raises(witt.EditError, match="broadcast"):        # torch's error, at this line
        p[:, 1].resid_post += torch.zeros(len(p) + 1, fm.d_model)
    with pytest.raises(ValueError, match="one value for every token"):
        p[witt.ALL][1].resid_post += torch.zeros(len(p), fm.d_model)   # generated positions too
    assert p.version == 0                                       # nothing was recorded
    p[:, 1].resid_post += torch.zeros(fm.d_model)               # broadcasts: fine


def test_gradients_are_pytorchs(fm):
    """torch.autograd.grad and backward(), with activations as inputs."""
    p, l = prompt(fm), at(fm.spec, 0.5)
    f = p[-1].logits.log_softmax(-1)[fm.token(" Paris")]
    (g,) = torch.autograd.grad(f, p[-1][l].resid_post)
    assert type(g) is torch.Tensor and g.shape == (fm.d_model,)
    ga, gb = torch.autograd.grad(f, [p[-1][l].resid_post, p[:, 1].resid_post])   # one backward for both
    assert torch.allclose(ga, g, atol=1e-5) and gb.shape == (len(p), fm.d_model)
    h = p[-1][l].resid_post
    h.retain_grad()                                              # as for any non-leaf tensor
    assert h.grad is None
    p[-1].logits.log_softmax(-1)[fm.token(" Paris")].backward()
    assert torch.allclose(h.grad, g, atol=1e-5)
    # A leaf and an activation together, and a leaf through an edit.
    w = torch.zeros(fm.d_model, requires_grad=True)
    q = prompt(fm)
    q[:, 1].resid_post += w
    loss = -q[-1].logits.log_softmax(-1)[fm.token(" Paris")]
    assert loss.requires_grad and not p[-1].logits[0].requires_grad
    gw, gh = torch.autograd.grad(loss, [w, q[-1][l].resid_post])
    assert gw.shape == gh.shape == (fm.d_model,) and gw.abs().sum() > 0
    loss2 = -q[-1].logits.log_softmax(-1)[fm.token(" Paris")]
    loss2.backward()
    assert torch.allclose(w.grad, gw, atol=1e-5) and float(loss2) == pytest.approx(float(loss), abs=1e-5)
    with torch.no_grad():                                        # nothing differentiable is run
        assert not q[-1].logits[0].requires_grad and not witt.compute(q[-1].logits[0]).requires_grad


def test_gradients_say_why_they_cannot(fm):
    p, l = prompt(fm), at(fm.spec, 0.5)
    for site in ("logits", "attn_pattern"):
        x = p[-1].logits if site == "logits" else p[-1][l].attn_pattern
        with pytest.raises(witt.SiteError, match=f"no gradient w.r.t. {site}"):
            torch.autograd.grad(p[-1].logits[0], x)
    held = p[-1][l].resid_post                                   # read at version 0
    p[-1][1].resid_post *= 0.5                                   # now version 1
    with pytest.raises(ValueError, match="read it again after the last edit"):
        torch.autograd.grad(p[-1].logits[0], held)
    other = fm.prompt("Something else entirely")
    with pytest.raises(ValueError, match="does not depend on"):
        torch.autograd.grad(p[-1].logits[0], other[-1][l].resid_post)
    with pytest.raises(TypeError, match="not to a value"):
        torch.autograd.grad(p[-1].logits[0], p[-1][l].resid_post * 2)
    with pytest.raises(RuntimeError, match="retain_grad"):
        p[-1][l].resid_post.requires_grad_()


def test_gradient_through_an_edit_value_reaches_its_source(fm):
    p, q, l = prompt(fm), fm.prompt("The Colosseum is in the city of"), at(fm.spec, 0.5)
    src = q[-1][l].resid_post
    p[-1][l].resid_post = src                                    # p now reads q's state
    (g,) = torch.autograd.grad(p[-1].logits[fm.token(" Paris")], src)   # not token 0: Gemma's pad row is zero
    assert g.shape == (fm.d_model,) and torch.isfinite(g).all() and g.abs().sum() > 0


def test_addressing_errors_are_site_errors(fm):
    p = prompt(fm)
    with pytest.raises(witt.SiteError, match="unknown module"):
        p[-1][1]["resid_middle"]
    with pytest.raises(KeyError):                                # also a KeyError, as before
        p[-1][fm.n_layers].resid_post
    try:
        p[-1][fm.n_layers].resid_post
    except witt.WittError as e:
        assert not str(e).startswith("'")                        # not quoted like a KeyError


def test_model_helpers(fm):
    s = fm.spec
    assert (fm.n_layers, fm.d_model, fm.vocab_size) == (s.n_layers, s.hidden_size, s.vocab_size)
    t = fm.token(" Paris")
    assert fm.tokenizer.decode([t]) == " Paris"
    with pytest.raises(ValueError, match="not one"):
        fm.token(" Paris, France")
    p = prompt(fm)
    assert len(p.tokens) == len(p.token_ids) == len(p) and fm.tokenizer.decode(p.token_ids) == p.text


def test_results_are_the_callers_to_change(fm):
    p = prompt(fm)
    x = witt.compute(p[-1][1].resid_post)
    x.add_(100.0)                                                # a plain tensor, the caller's own
    assert not torch.equal(witt.compute(p[-1][1].resid_post), x)  # the next read is not affected


def test_cpu_defaults_to_float32(model_name):
    m = witt.load(model_name, engine="torch", device="cpu")
    assert m.dtype == torch.float32
    assert "engine" in str(__import__("inspect").signature(witt.load)) and "dtype" in witt.load.__doc__


def test_a_dtype_by_its_name(model_name):
    m = witt.load(model_name, device="cpu", dtype="bfloat16", grad_dtype="torch.float32")
    assert m.dtype == torch.bfloat16 and m.prompt([1, 2])[0][0].resid_post.cpu().dtype == torch.bfloat16
    with pytest.raises(ValueError, match="no dtype 'float31'; a model runs in 'float32'"):
        witt.load(model_name, device="cpu", dtype="float31")


def test_a_serving_engine_runs_in_the_precision_asked_for_or_refuses(monkeypatch, model_name):
    """float32 used to be dropped on the way: the engine ran in the checkpoint's
    own precision, and its results were labelled float32."""
    import witt.backends as backends
    told = []

    def stand_in(name):
        real = serving_engine(name)
        return type(name, (), dict(DTYPES=real.DTYPES, MEMORY_SAVER=real.MEMORY_SAVER,
                                   __init__=lambda self, path, dtype, **kw: told.append((name, dtype))))
    serving_engine = backends.serving_engine
    monkeypatch.setattr(backends, "serving_engine", stand_in)
    for engine, dtype in (("sglang", torch.bfloat16), ("sglang", torch.float16), ("vllm", torch.float32)):
        backends.open_backends(model_name, engine=engine, dtype=dtype, device="cuda")
    assert told == [("sglang", "bfloat16"), ("sglang", "float16"), ("vllm", "float32")]
    for engine, dtype in (("sglang", torch.float32), ("vllm", torch.float64)):
        with pytest.raises(ValueError, match=f"{engine} runs in bfloat16 or float16.*not in float(32|64)"):
            backends.open_backends(model_name, engine=engine, dtype=dtype, device="cuda")
    assert len(told) == 3                                        # refused before anything started


def test_a_prompt_read_does_not_depend_on_what_runs_with_it(fm):
    p = prompt(fm)
    g = p.generate(3)
    alone = witt.compute(p[witt.ALL][1].resid_post)
    q = prompt(fm)
    h = q.generate(3)
    together, gen = witt.compute(q[witt.ALL][1].resid_post, h[:][1].resid_post)
    assert alone.shape == together.shape == (len(p), fm.d_model) and gen.shape == (2, fm.d_model)
    assert torch.allclose(alone, together, atol=1e-5)
    with pytest.raises(witt.CompileError, match="read them in the generation"):
        p[witt.GEN][1].resid_post.shape                      # positions that do not exist yet
    with pytest.raises(witt.CompileError, match="read them in the generation"):
        witt.compute(p[witt.GEN][1].resid_post)
    witt.compute(g[:][2].resid_post)                         # a kept generation, then more reads of it
    a, b = witt.compute(p[witt.ALL][2].resid_post, g[:][2].resid_post)
    assert a.shape == (len(p), fm.d_model) and b.shape == (2, fm.d_model)


def test_equal_reductions_are_one_capture_and_hit_the_cache(fm):
    p, l = prompt(fm), at(fm.spec, 0.5)
    B = torch.randn(3, fm.d_model)

    def three():
        return (p[-1].logits.log_softmax(-1)[[1, 2]], p[:, l].resid_post @ B.T,
                p[-1][:].resid_post.lens().topk(3))
    witt.compute(*three())
    first = fm.last
    assert len(first.plan.states) == 1
    witt.compute(*three())                                       # new tensors, the same reductions
    assert fm.last.reused == list(fm.last.plan.states)           # every capture came from the cache
    a, b = witt.compute(p[-1][:].resid_post.lens().topk(2), p[-1][:].resid_post.lens().topk(2))
    caps = next(iter(fm.last.plan.states.values())).captures
    assert sum("lens>topk2" in str(k[3].describe() if k[3] else "") for k in caps) == fm.n_layers   # one per layer, not two
    assert torch.equal(a.indices, b.indices)


def test_a_prompt_keeps_its_own_hidden_states_and_a_clone_starts_with_them(fm):
    """What is kept belongs to its prompt: read again it is not run again; a
    clone starts with it; the same text made into a prompt again is another
    prompt and runs; a prompt gone, what was kept for it goes too."""
    import gc
    text, l = "Seven quiet herons crossed the river", at(fm.spec, 0.5)
    first = fm.prompt(text)
    before = first[:, l].resid_post.cpu()
    for _ in range(3):
        assert torch.equal(first[:, l].resid_post.cpu(), before) and fm.last.executed == []
        branch = first.clone()                     # a branch, as a sweep makes its variants
        assert torch.equal(branch[:, l].resid_post.cpu(), before) and fm.last.executed == []
    again = fm.prompt(text)                        # made afresh: its own prompt
    assert torch.equal(again[:, l].resid_post.cpu(), before) and len(fm.last.executed) == 1
    branch[0, l].resid_post *= 2
    edited = branch[:, l].resid_post.cpu()
    assert len(fm.last.executed) == 1 and not torch.equal(edited, before)
    held = fm.executor.store.nbytes
    del first, again, branch
    gc.collect()
    assert fm.executor.store.nbytes < held                 # nothing kept for prompts that are gone
    fm.prompt(text)[:, l].resid_post.cpu()
    assert len(fm.last.executed) == 1


def test_one_selector_rule_for_prompts_and_generations(fm):
    import numpy as np
    p, d = prompt(fm), fm.d_model
    g = p.generate(4)
    for root in (p, g):
        with pytest.raises(TypeError, match="bool"):
            root[True]
        with pytest.raises(TypeError, match="integers"):
            root[[1.7]]
        assert root[torch.tensor(1)][1].resid_post.shape == (d,)         # 0-d: no axis
        assert root[np.int64(1)][1].resid_post.shape == (d,)
        assert root[torch.tensor([0, 1])][1].resid_post.shape == (2, d)
    assert p[[]][1].resid_post.shape == (0, d) and witt.compute(p[[]][1].resid_post).shape == (0, d)
    with pytest.raises(witt.SiteError, match="twice"):
        p[-1][[0, -fm.n_layers]].resid_post
    with pytest.raises(witt.SiteError, match="no layer"):
        p[-1][3:3].resid_post


def test_group_edits_record_on_every_member(fm):
    gr = fm.prompts(["The Eiffel Tower is in the city of", "The Colosseum is in the city of"])
    r = gr[:][-1][1].resid_post
    r *= 0.5
    r -= torch.ones(fm.d_model)
    assert [p.version for p in gr.prompts] == [2, 2]
    assert [[x.op for x in p._ir_prompt.patches] for p in gr.prompts] == [["scale", "add"]] * 2
    gr[:][-1][2].resid_post *= 0.0                               # through the container: a scale, not a set
    assert all(p._ir_prompt.patches[-1].op == "scale" for p in gr.prompts)
    v, i = witt.compute(gr[:][-1].logits.topk(3))
    assert v.shape == i.shape == (2, 3)
    one = gr[:][-1][1].resid_post[1]                             # a member of the stack: its place
    one.zero_()
    assert [p.version for p in gr.prompts] == [3, 4]


def test_a_seed_fixes_the_sample(fm):
    p, q = prompt(fm), prompt(fm)
    a = p.generate(8, temperature=1.0, seed=7)
    b = q.generate(8, temperature=1.0, seed=7)
    other = fm.prompt("Unrelated text in the same batch").generate(8, temperature=1.0)
    c = prompt(fm).generate(8, temperature=1.0, seed=8)
    ta, tb, _, tc = witt.compute(a, b, other, c)
    assert torch.equal(ta, tb) and not torch.equal(ta, tc)
    alone = witt.compute(prompt(fm).generate(8, temperature=1.0, seed=7))
    assert torch.equal(alone, ta)                                # whatever else is batched with it
    g = fm.prompts(["The Eiffel Tower is in the city of"] * 2).generate(6, temperature=1.0, seed=3)
    assert g.generations[0].token_ids == g.generations[1].token_ids   # members share the seed


def test_text_stops_at_the_end_of_sequence(fm, monkeypatch):
    g = prompt(fm).generate(6)
    toks = g.token_ids
    assert g.text == fm.tokenizer.decode(toks) or any(t in fm.eos_ids for t in toks)
    monkeypatch.setattr(fm, "eos_ids", frozenset({toks[2]}))   # pretend the third token ends it
    cut = toks.index(toks[2])
    assert g.text == fm.tokenizer.decode(toks[:cut]) and len(g.token_ids) == 6


def test_addresses_fail_at_the_bracket_that_is_wrong(fm):
    p = prompt(fm)
    with pytest.raises(witt.SiteError, match="out of range"):
        p[-1][fm.n_layers]                                       # the layer bracket, not later
    with pytest.raises(witt.SiteError, match="unknown module 'mlp_in'"):
        p[3][2].mlp_in
    assert p[-1]["logits"].shape == p[-1].logits.shape == (fm.vocab_size,)
    assert p[-1, 1, "resid_post"].shape == (fm.d_model,)         # a tuple binds all three


def test_a_knockout_that_starves_a_query_fails_where_written(fm):
    p = prompt(fm)
    l = fm.spec.layers_with("attn_pattern")[0]
    with pytest.raises(ValueError, match="no key to attend to"):
        p[-1, l].attn_pattern[0].block_(range(0, len(p)))
    p[-1, l].attn_pattern[0].block_(range(0, len(p) - 1))        # its own key is left: fine
    q = prompt(fm)
    q[-1, l].attn_pattern[0, :2].block_()                        # the keys, by the index
    assert torch.equal(q._ir_prompt.patches[0].value.tensor[0], torch.tensor([1.0, 1.0] + [0.0] * (len(q) - 2)))
    assert fm.spec.layers_with("logits") == [fm.n_layers - 1] and fm.spec.layers_with("embed") == [0]


def test_one_token_named_twice_fails_at_the_bracket(fm):
    p = prompt(fm)
    with pytest.raises(ValueError, match="twice"):
        p[[0, -len(p)]]


def test_a_monitor_sees_every_token_even_before_its_values_start(fm):
    g = prompt(fm).generate(8)
    mon = witt.monitor(g, h=g[3:][1].resid_post.norm(dim=-1), when="the")
    evs = list(witt.monitor(g, h=g[3:][1].resid_post.norm(dim=-1)))
    assert [e.step for e in evs] == list(range(3, 7))
    for e in evs:
        assert e.token_ids == g.token_ids[:e.step + 1]           # steps 0-2 have no rows, still known
    list(mon)                                                    # a text trigger runs on them without error


def test_a_read_fills_only_what_it_refers_to(fm):
    """A read keeps exactly the entries it refers to, never more (no
    read-ahead): a loop of single reads runs the prompt once per read, and each
    run keeps one vector. Read again, the same entries come from the store."""
    import gc
    p = fm.prompt("A loop of single reads, in a prompt of its own")   # nothing kept for it yet
    calls, real, store = [], fm.executor.forward.execute, fm.executor.store

    def counting(reqs, **kw):
        calls.append(len(reqs))
        return real(reqs, **kw)

    gc.collect()                                                 # what earlier prompts kept is gone
    fm.executor.forward.execute = counting
    try:
        before = store.nbytes
        norms = [float(p[-1][l].resid_post.norm()) for l in range(fm.n_layers)]
        assert len(calls) == fm.n_layers                         # one run a read
        one = fm.d_model * torch.empty(0, dtype=fm.dtype).element_size()
        assert store.nbytes - before == fm.n_layers * one        # one vector a read
        assert [float(p[-1][l].resid_post.norm()) for l in range(fm.n_layers)] == norms
        whole = witt.compute(p[-1, :].resid_post.norm(dim=-1))
        assert len(calls) == fm.n_layers                         # every entry of both was kept
        rows = [p[t][1].mlp_out.sum().item() for t in range(len(p))]
        assert len(calls) == fm.n_layers + len(p)                # another module: blank
    finally:
        fm.executor.forward.execute = real
    assert torch.allclose(torch.tensor(norms), whole, atol=1e-4)
    assert torch.allclose(torch.tensor(rows), witt.compute(p[:, 1].mlp_out.sum(-1)), atol=1e-3)


def test_a_clone_is_a_branch(fm):
    p, l = prompt(fm), at(fm.spec, 0.5)
    p[-1][l].resid_post *= 0.5
    q = p.clone()
    q[-1][l].resid_post += torch.ones(fm.d_model)
    assert (p.version, q.version) == (1, 2) and q.token_ids == p.token_ids
    a, b = witt.compute(p[-1][l].resid_post, q[-1][l].resid_post)
    assert torch.allclose(b, a + 1, atol=1e-4)
    lp = p.logprob()                                             # each token given the ones before
    z = witt.compute(p[:-1].logits).log_softmax(-1)
    want = z[torch.arange(len(p) - 1), torch.tensor(p.token_ids[1:])]
    assert lp.shape == (len(p) - 1,) and torch.allclose(lp.cpu(), want, atol=1e-4)


def test_an_sae_encodes_x_or_x_minus_the_decoder_bias_as_it_was_trained(fm, tmp_path):
    """SAELens SAEs may subtract the decoder bias before encoding; Gemma Scope
    does not. Reads and edits follow the SAE's own convention."""
    import json

    import numpy as np
    from conftest import random_sae
    from witt import SAE
    base = random_sae(fm.d_model, torch.Generator().manual_seed(1), width=16)
    arrays = {k: getattr(base, k).numpy() for k in ("W_enc", "b_enc", "W_dec", "b_dec")}
    np.savez(tmp_path / "params.npz", **arrays, threshold=np.zeros(16, dtype=np.float32))
    scope = SAE.load(str(tmp_path / "params.npz"))                   # Gemma Scope's layout
    assert scope.centered is False and SAE.load(str(tmp_path / "params.npz"), centered=True).centered
    (tmp_path / "cfg.json").write_text(json.dumps({"apply_b_dec_to_input": True}))
    assert SAE.load(str(tmp_path / "params.npz")).centered is True   # its config says
    p = fm.prompt("The Eiffel Tower is in the city of")
    x = p[:, 1].resid_post.cpu().float()
    for sae, pre in ((scope, x @ base.W_enc + base.b_enc), (base, (x - base.b_dec) @ base.W_enc + base.b_enc)):
        want = pre.clamp_min(0)
        assert torch.allclose(sae.encode(x), want, atol=1e-5)
        got = sae.encode(p[:, 1].resid_post)[..., [3, 7]].cpu()      # where the activation lives
        assert torch.allclose(got.float(), want[:, [3, 7]], atol=1e-4)


def test_with_a_model_scopes_the_lines_under_it(fm):
    with pytest.raises(RuntimeError, match="with m:"):
        witt.prompt("a b c")
    with fm as m:
        assert m is fm and witt.current() is fm
        p = witt.prompt("The cat sat")
        assert p[-1][1].resid_post.shape == (fm.d_model,)       # a shape at once, as ever
        assert len(witt.prompts(["a b", "c d"])) == 2
        assert witt.token(" cat") == fm.token(" cat")
        with fm:                                                # clauses nest
            assert witt.current() is fm
        assert witt.current() is fm
        with pytest.raises(ValueError):                         # an error leaves the clause
            with fm:
                raise ValueError
        assert witt.current() is fm
    with pytest.raises(RuntimeError):
        witt.current()
    assert torch.equal(p[-1][1].resid_post.cpu(),               # the prompt keeps its model
                       fm.prompt("The cat sat")[-1][1].resid_post.cpu())


def test_the_scope_is_per_thread(fm):
    import threading
    seen = []
    with fm:
        def other():
            try:
                witt.current()
            except RuntimeError:
                seen.append("none")
        t = threading.Thread(target=other); t.start(); t.join()
    assert seen == ["none"]


# -- a checkpoint with its own code ------------------------------------------------------

def test_a_checkpoint_with_its_own_code_runs_only_when_trusted(tmp_path, monkeypatch, tokenizer):
    import transformers.dynamic_module_utils as dynamic
    from transformers import LlamaConfig, LlamaForCausalLM
    monkeypatch.setattr(dynamic, "HF_MODULES_CACHE", str(tmp_path / "modules"))
    path = tmp_path / "checkpoint"
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                                 num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
                     ).save_pretrained(path)
    tokenizer.save_pretrained(path)
    plain = witt.load(str(path), device="cpu")
    want = plain.prompt("Hello there")[:][1].resid_post.cpu()

    (path / "own.py").write_text(
        "from transformers import LlamaConfig, LlamaForCausalLM\n"
        "class OwnConfig(LlamaConfig):\n    model_type = 'own'\n"
        "class OwnForCausalLM(LlamaForCausalLM):\n    config_class = OwnConfig\n")
    config = json.loads((path / "config.json").read_text())
    config.update(model_type="own", architectures=["OwnForCausalLM"],
                  auto_map={"AutoConfig": "own.OwnConfig", "AutoModelForCausalLM": "own.OwnForCausalLM"})
    (path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="trust_remote_code=True"):
        witt.load(str(path), device="cpu")
    own = witt.load(str(path), device="cpu", trust_remote_code=True)
    assert type(own.engine.model).__name__ == "OwnForCausalLM"
    assert torch.equal(own.prompt("Hello there")[:][1].resid_post.cpu(), want)
