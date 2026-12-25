"""A serving engine (SGLang or vLLM: WITT_SERVING) against the oracle, plus
properties only an engine can break.

Engine options come from WITT_ENGINE_ARGS (JSON), so the same suite runs under
each engine's default configuration (overlap/async scheduling, CUDA graphs,
prefix cache all on) and under a conservative one. Layers are chosen as
fractions of depth and sites from the model's spec, so the suite runs on any
supported architecture.
"""
import json
import os
from pathlib import Path

import warnings

import pytest
import torch

from conftest import (HAS_CUDA, LAYER_MODULES, SERVING, at, encode, everywhere, natural_pins, random_sae,
                      serving_backend, strictly_ordered_bf16)
from witt import lowrank
from witt.backends.base import BackendError, BackendRequest
from witt.ir import Sampling
from witt.transforms import Transform
from witt.wire import Positions, WireOp, WireProgram, WireRead

pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="needs a usable CUDA GPU")
pytest.importorskip(SERVING)

ENGINE_ARGS = json.loads(os.environ.get("WITT_ENGINE_ARGS", "{}"))
GRAPHS_ON = not ENGINE_ARGS.get("disable_cuda_graph" if SERVING == "sglang" else "enforce_eager", False)
PREFIX_CACHE_ON = (not ENGINE_ARGS.get("disable_radix_cache", False) if SERVING == "sglang"
                   else ENGINE_ARGS.get("enable_prefix_caching", True))
PROMPT = "The capital of Australia is Canberra, and the capital of New Zealand is"
STATS = []


@pytest.fixture(scope="module")
def eng(model_name):
    backend = serving_backend(model_name, memory=0.3, chunk=64)
    yield backend
    backend.close()


def cached_tokens(res) -> int:
    """How many prompt tokens the engine served from its prefix cache."""
    return res.meta[SERVING]["cached_tokens"]


# bf16 engine vs fp32 oracle. Calibrated on HF's own bf16-vs-fp32 error, which
# reaches cos 0.975 / rel 0.149 at some sites (e.g. Qwen2.5 attn_z.0): looser
# than that would be noise-fitting, tighter would fail on bf16 itself. Hook
# placement is proven separately by precision-free tests (exact sets, site
# identities, bitwise non-interference); this bound only has to catch a
# misplaced hook, which lands far below it.
def close(name, a, b, *, cos=0.97, rel=0.15):
    a, b = a.float(), b.float()
    assert a.shape == b.shape, f"{name}: {tuple(a.shape)} vs {tuple(b.shape)}"
    if a.numel() == 0:
        return
    c = torch.nn.functional.cosine_similarity(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), -1)
    r = float((a - b).norm() / b.norm().clamp_min(1e-6))
    STATS.append((name, float(c.min()), r))
    assert float(c.min()) >= cos and r <= rel, f"{name}: min cos {float(c.min()):.4f}, rel err {r:.4f}"


def bf16(t):
    return t.to(torch.bfloat16).float()


def layer_with(spec, module, frac):
    """The first layer at or after a fraction of depth that has this module."""
    have = [l for l in range(spec.n_layers) if spec.missing(l, module) is None]
    if not have:
        pytest.skip(f"this model has no {module}")
    return next((l for l in have if l >= at(spec, frac)), have[-1])


def run(backend, ids, program=None, n=0):
    return backend.execute([BackendRequest(ids, program or WireProgram(), max_new_tokens=n)])[0]


def agreed_tokens(eng_ids, hf, ids, program, hf_ids, eng=None):
    """How many greedy tokens agree, asserting that any divergence is a near-tie.

    With random weights two candidates can be closer than bf16 resolves, and the
    engine may take the other one. That is accepted only where the oracle's own
    logit gap between the two is within the engine's precision there: 5% of the
    logits' spread, or (given ``eng``) three times the RMS error of the logits
    the engine's generation computed at that step, which recurrent (linear-attention)
    layers in bf16 make larger. A misplaced edit moves logits far more. Tokens after a
    divergence are incomparable, so the count stops.
    """
    k = next((i for i, (x, y) in enumerate(zip(eng_ids, hf_ids)) if x != y), None)
    if k is None:
        assert len(eng_ids) == len(hf_ids)
        return len(hf_ids)
    prefix, last = list(ids) + list(hf_ids[:k]), hf.spec.n_layers - 1
    h = run(hf, prefix, WireProgram(ops=program.ops, reads=[
        WireRead("h", last, "final_norm", Positions.list([len(prefix) - 1]))])).result["h"]
    with torch.no_grad():
        logits = hf.model.lm_head(h.to(hf.device)).float().cpu()[0]
    cap = getattr(hf.model.config.get_text_config(), "final_logit_softcapping", None)
    if cap:
        logits = torch.tanh(logits / cap) * cap
    bound = 0.05 * float(logits.std())
    if eng is not None:
        # The engine's own logits at the divergent step, as its generation computed
        # them (a decode step from the second token on).
        z = run(eng, ids, WireProgram(ops=program.ops, reads=[
            WireRead("z", last, "logits", Positions.list([len(prefix) - 1]))]), n=k + 1).result["z"]
        # A flip turns on the difference of two noisy logits (spread √2·RMS);
        # 3·RMS is about its 98th percentile.
        bound = max(bound, 3 * float((z.float().cpu()[0] - logits).pow(2).mean().sqrt()))
    gap = float(logits[hf_ids[k]] - logits[eng_ids[k]])
    assert gap <= bound, (
        f"token {k}: engine chose {eng_ids[k]}, oracle {hf_ids[k]} by a logit gap of {gap:.4f} "
        f"(bound {bound:.4f})")
    return k


# ---------------------------------------------------------------------------

def test_plugin_is_active(eng, tokenizer):
    ids = encode(tokenizer, "Hello world")
    res = run(eng, ids, WireProgram(reads=[WireRead("r", 0, "resid_post", Positions.range(0, len(ids)))]))
    assert res.meta["forwards"] >= 1
    assert tuple(res.result["r"].shape) == (len(ids), eng.spec.hidden_size)
    assert res.result.positions("r").tolist() == list(range(len(ids)))


def test_clean_captures_match_oracle(eng, oracle, tokenizer):
    ids = encode(tokenizer, PROMPT)
    prog = WireProgram(reads=everywhere(eng.spec, Positions.range(0, len(ids))))
    prog = WireProgram(ops=natural_pins(oracle, ids, prog), reads=prog.reads)
    a, b = run(eng, ids, prog).result, run(oracle, ids, prog).result
    assert set(a.reads) == set(b.reads)
    for name in a.reads:
        assert torch.equal(a.positions(name), b.positions(name)), name
        close(name, a[name], b[name])


def test_router_logits_match_oracle(eng, oracle, tokenizer):
    """Natural routing, unpinned, at the first MoE layer: no expert choice
    upstream of it can differ between the backends."""
    if not eng.spec.moe_layers:
        pytest.skip("dense model")
    ids, l = encode(tokenizer, PROMPT), eng.spec.moe_layers[0]
    prog = WireProgram(reads=[WireRead("r", l, "router_logits", Positions.range(0, len(ids)))])
    close(f"router_logits.{l}", run(eng, ids, prog).result["r"], run(oracle, ids, prog).result["r"])


def test_site_identities_hold_inside_the_engine(eng, oracle, tokenizer):
    """The engine's own captures obey the residual-stream identities at every layer,
    including the last (captured through the final-norm path). Independent of
    the oracle, so it separates hook placement from cross-precision noise."""
    ids = encode(tokenizer, PROMPT)
    spec = eng.spec
    prog = WireProgram(reads=everywhere(spec, Positions.range(0, len(ids))))
    r = run(eng, ids, prog).result
    for l in range(spec.n_layers):
        pre = r["embed.0"] if l == 0 else r[f"resid_post.{l - 1}"]
        mid = pre.float() + r[f"attn_out.{l}"].float()
        post = r[f"resid_mid.{l}"].float() + r[f"mlp_out.{l}"].float()
        # one bf16 rounding of a sum: error relative to the larger operand
        for name, got, want, scale in (
                (f"resid_mid.{l}", r[f"resid_mid.{l}"].float(), mid, pre.float().abs() + r[f"attn_out.{l}"].float().abs()),
                (f"resid_post.{l}", r[f"resid_post.{l}"].float(), post,
                 r[f"resid_mid.{l}"].float().abs() + r[f"mlp_out.{l}"].float().abs())):
            assert bool(((got - want).abs() <= scale * 2 ** -7 + 1e-3).all()), name
    last = spec.n_layers - 1
    norm = oracle.module(oracle.layout.sites["final_norm"][0].path)    # the checkpoint's own norm
    with torch.no_grad():
        want = norm(r[f"resid_post.{last}"].float().to(oracle.device)).float().cpu()
    close(f"final_norm.{last} = norm(resid_post.{last})", r[f"final_norm.{last}"], want,
          cos=0.999, rel=0.02)


@pytest.mark.parametrize("module,frac", [
    ("embed", 0.0), ("attn_z", 0.2), ("attn_out", 0.3), ("resid_mid", 0.4),
    ("router_logits", 0.5), ("mlp_act", 0.0), ("mlp_out", 0.6), ("resid_post", 0.7),
    ("final_norm", 1.0)])
def test_set_reads_back_exactly(eng, tokenizer, module, frac):
    spec = eng.spec
    layer = layer_with(spec, module, frac)
    cols = (spec.head_dim, 2 * spec.head_dim) if module == "attn_z" else None   # one head
    ids = encode(tokenizer, PROMPT)
    width = spec.feature_dim(module) if cols is None else cols[1] - cols[0]
    target = bf16(torch.randn(width) * 2)
    prog = WireProgram(ops=[WireOp(layer, module, Positions.list([4]), "set", value=target, cols=cols)],
                       reads=[WireRead("r", layer, module, Positions.range(0, len(ids)), cols=cols)])
    got = run(eng, ids, prog).result["r"].float()
    assert torch.equal(got[4], target)
    clean = run(eng, ids, WireProgram(reads=prog.reads)).result["r"].float()
    assert torch.equal(got[:4], clean[:4])                     # causality: earlier rows untouched


def test_set_on_stream_is_the_whole_stream(eng, tokenizer):
    """A residual-stream set replaces contribution and residual together."""
    ids = encode(tokenizer, PROMPT)
    l = at(eng.spec, 0.4)
    target = bf16(torch.randn(eng.spec.hidden_size))
    prog = WireProgram(ops=[WireOp(l, "resid_post", Positions.list([3]), "set", value=target)],
                       reads=[WireRead("post", l, "resid_post", Positions.list([3])),
                              WireRead("mid", l + 1, "resid_mid", Positions.list([3])),
                              WireRead("att", l + 1, "attn_out", Positions.list([3]))])
    r = run(eng, ids, prog).result
    assert torch.equal(r["post"][0].float(), target)
    close("next resid_mid = set + attn_out", r["mid"].float(), target + r["att"].float(),
          cos=0.999, rel=0.01)


def test_edits_match_oracle(eng, oracle, tokenizer):
    ids = encode(tokenizer, PROMPT)
    spec, P = eng.spec, len(ids)
    g = torch.Generator().manual_seed(0)
    direction = torch.randn(spec.hidden_size, generator=g)
    direction /= direction.norm()
    ops = [
        WireOp(at(spec, 0.15), "resid_post", Positions.range(2, 6), "add",
               value=torch.randn(spec.hidden_size, generator=g) * 4),
        WireOp(at(spec, 0.25), "attn_out", Positions.range(0, P), "scale", scale=0.5),
        WireOp(at(spec, 0.35), "resid_mid", Positions.range(0, P), "project_out", value=direction),
        WireOp(layer_with(spec, "attn_z", 0.1), "attn_z", Positions.list([5, 6]), "set",
               value=torch.zeros(spec.head_dim), cols=(spec.head_dim, 2 * spec.head_dim)),
        WireOp(at(spec, 0.45), "mlp_out", Positions.list([P - 1]), "scale", scale=0.0),
    ]
    some = torch.rand(spec.hidden_size, generator=g) > 0.2             # a put: numbers at a fifth of the features
    ops += [WireOp(at(spec, 0.2), "resid_post", Positions.range(1, P), "mul",
                   value=0.5 + torch.rand(spec.hidden_size, generator=g)),
            WireOp(at(spec, 0.4), "resid_post", Positions.range(0, P), "put",
                   value=torch.randn(spec.hidden_size, generator=g).masked_fill(some, float("nan"))),
            WireOp(at(spec, 0.5), "mlp_out", Positions.list([1, 3]), "put",
                   value=torch.randn(2, spec.hidden_size, generator=g).masked_fill(some, float("nan")))]
    sae = random_sae(spec.hidden_size, g)
    ops += [WireOp(at(spec, 0.55), "resid_mid", Positions.range(1, P), "feature_set",
                   value=sae.editor([1, 5, 9], 4.0)),
            WireOp(at(spec, 0.65), "mlp_out", Positions.range(0, P), "feature_scale",
                   value=sae.editor([0, 2], [0.0, 3.0])),
            WireOp(at(spec, 0.7), "resid_post", Positions.range(2, P), "lowrank",
                   value=lowrank.pack(torch.randn(spec.hidden_size, 2, generator=g) / spec.hidden_size ** 0.5,
                                      torch.randn(2, generator=g), torch.randn(2, spec.hidden_size, generator=g)))]
    ops += natural_pins(oracle, ids, WireProgram(ops=ops), n=4)
    reads = [WireRead(f"resid_post.{l}", l, "resid_post", Positions.range(0, P))
             for l in sorted({at(spec, f) for f in (0.15, 0.3, 0.35, 0.6, 1.0)})]
    reads.append(WireRead("final", spec.n_layers - 1, "final_norm", Positions.range(0, P)))
    prog = WireProgram(ops=ops, reads=reads)
    a, b = run(eng, ids, prog, n=4), run(oracle, ids, prog, n=4)
    for name in a.result.reads:
        close(name, a.result[name], b.result[name])
    agreed_tokens(a.output_ids, oracle, ids, prog, b.output_ids, eng)


@pytest.mark.parametrize("kind", ["add", "mul", "put"])
def test_decode_steering_matches_oracle(eng, oracle, tokenizer, kind):
    ids, spec = encode(tokenizer, "I think the weather today is"), eng.spec
    g = torch.Generator().manual_seed(1)
    v = torch.randn(spec.hidden_size, generator=g) * 20
    if kind == "mul":
        v = v.abs() / 10
    elif kind == "put":                                       # numbers at half of the features
        v = v.masked_fill(torch.rand(spec.hidden_size, generator=g) > 0.5, float("nan"))
    steer = [WireOp(at(spec, 0.35), "resid_post", Positions.range(len(ids), None), kind, value=v)]
    prog = WireProgram(ops=steer + natural_pins(oracle, ids, WireProgram(ops=steer), n=8),
                       reads=[WireRead("r", at(spec, 0.5), "resid_post", Positions.range(0, None))])
    a, b = run(eng, ids, prog, n=8), run(oracle, ids, prog, n=8)
    assert a.result.positions("r").tolist() == list(range(len(ids) + 7))
    steered = a.result["r"][len(ids):].float()                 # live at every token decoded (whatever it says:
    clean = run(eng, ids, WireProgram(reads=prog.reads), n=8).result["r"][len(ids):].float()     # tiny models repeat)
    assert float(((steered - clean).norm(dim=-1) / clean.norm(dim=-1)).min()) > 0.1
    n = agreed_tokens(a.output_ids, oracle, ids, prog, b.output_ids, eng)
    assert n >= 3, "too few agreeing tokens to compare decode-time steering"
    close("steered resid_post", a.result["r"][:len(ids) + n], b.result["r"][:len(ids) + n])


def test_every_step_with_work_is_counted(eng, tokenizer):
    """In a decode graph of its own, or eager until there is one (test_engine_graphs.py)."""
    ids = encode(tokenizer, "Count: one, two, three,")
    prog = WireProgram(reads=[WireRead("r", at(eng.spec, 0.3), "resid_post", Positions.range(0, None))])
    res = run(eng, ids, prog, n=8)
    decode_forwards = 7                                        # 8 tokens -> 7 decode steps feed tokens back
    counted = res.meta["eager_forwards"] + res.meta["graph_forwards"]
    assert counted >= decode_forwards if GRAPHS_ON else counted == 0
    assert res.result.positions("r").tolist() == list(range(len(ids) + 7))


def test_clean_neighbor_is_bitwise_unaffected(eng, oracle, tokenizer):
    """Edits to one request must not leak into another request's rows.

    Bitwise, when the engine batches the two runs alike. vLLM's engine core
    takes requests as they arrive, so from one call to the next the two may
    share a forward or not, and bf16 rounding then differs (seen on
    DeepSeek-V2, one run in three): there the rows must agree to rounding,
    which a leak of B's edits (+9 on every element) is far from. A mixture of
    experts keeps its experts at A's tokens, which could change with the rounding."""
    a_ids = encode(tokenizer, PROMPT)
    b_ids = encode(tokenizer, "Paris is the capital of a country called")
    spec = eng.spec
    last = spec.n_layers - 1
    layers = sorted({0, at(spec, 0.4), at(spec, 0.8), last})
    reads_a = WireProgram(ops=natural_pins(oracle, a_ids, WireProgram(), n=6),
                          reads=everywhere(spec, Positions.range(0, len(a_ids)), layers=layers))
    reads_b = WireProgram(reads=[WireRead("r", 0, "embed", Positions.list([0]))])
    edits_b = WireProgram(ops=[WireOp(l, m, Positions.range(0, None), "add", value=torch.ones(spec.feature_dim(m)) * 9)
                               for l in range(spec.n_layers)
                               for m in ("resid_post", "attn_out", "router_logits", "mlp_act")
                               if spec.missing(l, m) is None],
                          reads=reads_b.reads)
    reqs = lambda b: [BackendRequest(a_ids, reads_a, max_new_tokens=6),   # noqa: E731
                      BackendRequest(b_ids, b, max_new_tokens=6)]
    one, two = eng.execute(reqs(reads_b)), eng.execute(reqs(edits_b))
    assert one[1].output_ids != two[1].output_ids              # the edits did take effect on B
    assert one[0].output_ids == two[0].output_ids
    for name in one[0].result.reads:
        a, b = one[0].result[name].float(), two[0].result[name].float()
        if torch.equal(a, b):
            continue
        diff = float((a - b).abs().max())
        warnings.warn(f"{name}: not bitwise equal, max difference {diff:.3g} "
                      f"(values up to {float(b.abs().max()):.3g})")
        assert SERVING == "vllm" and diff <= 0.05 * (1 + float(b.abs().max())), (name, diff)


def test_a_run_that_only_reads_ends_after_the_deepest_layer_it_needs(eng, oracle, tokenizer):
    """The same vectors, bit for bit, as from the whole model, which one
    generated token asks for. Both alone and in a batch with requests that
    generate, whose tokens stay what they were (a mixture of experts keeps its
    experts: vLLM alone, too, takes others in another batch, and says other words)."""
    ids, spec = encode(tokenizer, PROMPT), eng.spec
    l, last = at(spec, 0.3), spec.n_layers - 1
    ops = [WireOp(0, "resid_post", Positions.list([1]), "scale", scale=2.0)]
    pins = [op for op in natural_pins(oracle, ids, WireProgram(ops=ops)) if op.layer <= l]     # batched or alone
    program = WireProgram(ops=ops + pins,
                          reads=[WireRead(m, l, m, Positions.range(0, len(ids)))
                                 for m in LAYER_MODULES if spec.missing(l, m) is None])
    short, whole = run(eng, ids, program), run(eng, ids, program, n=1)
    assert short.meta["short_forwards"] == short.meta["forwards"] >= 1
    assert whole.meta["short_forwards"] == 0
    for name in short.result.reads:
        assert torch.equal(short.result[name], whole.result[name]), name
    end = WireProgram(reads=[WireRead("h", last, "final_norm", Positions.list([2]))])
    assert run(eng, ids, end).meta["short_forwards"] == 0         # it needs every layer
    kept = natural_pins(oracle, ids, WireProgram(), n=6)
    plain = run(eng, ids, WireProgram(ops=kept), n=6).output_ids
    mixed = eng.execute([BackendRequest(ids, program), BackendRequest(ids, WireProgram(ops=kept), max_new_tokens=6),
                         BackendRequest(ids, WireProgram(ops=kept, reads=end.reads), max_new_tokens=6),
                         BackendRequest(ids, program)])
    assert mixed[1].output_ids == plain == mixed[2].output_ids
    for res in (mixed[0], mixed[3]):
        for name in short.result.reads:
            close(f"batched {name}", res.result[name], whole.result[name], cos=0.99, rel=0.05)


def test_chunked_prefill_matches_oracle(eng, oracle, tokenizer):
    text = " ".join(f"item {i} is {i * 7 % 13}." for i in range(40))
    ids = encode(tokenizer, text)
    assert len(ids) > 3 * 64                                   # >= 4 prefill chunks of 64
    P, spec = len(ids), eng.spec
    target = bf16(torch.randn(spec.hidden_size))
    l1, l2 = at(spec, 0.25), at(spec, 0.75)
    ops = [WireOp(l1, "resid_post", Positions.list([150]), "set", value=target)]
    prog = WireProgram(ops=ops + natural_pins(oracle, ids, WireProgram(ops=ops)),
                       reads=[WireRead("r", l1, "resid_post", Positions.range(0, P)),
                              WireRead("s", l2, "resid_post", Positions.range(100, P))])
    a = run(eng, ids, prog)
    b = run(oracle, ids, prog)
    assert a.meta["forwards"] >= 4
    assert torch.equal(a.result["r"][150].float(), target)
    close(f"chunked resid_post.{l1}", a.result["r"], b.result["r"])
    # Deep in the stack a few rows drift in bf16 whether or not anything is
    # patched, by an amount set by the engine's kernels (Qwen3-0.6B, last prompt
    # row at 3/4 depth: cos 0.990 on SGLang, 0.961 on vLLM). The edit must add
    # nothing to that, so the bound is the clean run's own floor.
    clean = WireProgram(ops=natural_pins(oracle, ids, WireProgram()), reads=prog.reads[1:])
    floor = torch.nn.functional.cosine_similarity(
        run(eng, ids, clean).result["s"].float(), run(oracle, ids, clean).result["s"].float(), -1)
    close(f"chunked resid_post.{l2}", a.result["s"], b.result["s"],
          cos=min(0.97, float(floor.min()) - 0.01))


def test_prefix_cache_never_serves_or_stores_patched_state(eng, tokenizer):
    """A patched request must neither reuse a cached clean prefix nor leave its
    patched KV where a clean request could reuse it.

    Clean runs are compared in the *same* cache state: a fresh prefill and a
    cached-prefix run take different kernel shapes, and that alone may flip a
    near-tie in greedy decoding, with no patch involved.
    """
    ids = encode(tokenizer, " ".join([PROMPT] * 6) + " (cache isolation)")
    plain = BackendRequest(ids, WireProgram(), max_new_tokens=8)
    eng.execute([plain])                                       # populate the cache
    before = eng.execute([plain])[0]                           # a cached-prefix run
    if PREFIX_CACHE_ON and cached_tokens(before) == 0:
        # Hybrid linear-attention models cache recurrent state only at engine-chosen
        # points; with no clean prefix reused there is nothing to isolate.
        pytest.skip("the engine reused no prefix of this prompt for this model")
    target = bf16(torch.randn(eng.spec.hidden_size) * 50)
    l = at(eng.spec, 0.2)
    patched = WireProgram(ops=[WireOp(l, "resid_post", Positions.range(0, len(ids)), "set", value=target)],
                          reads=[WireRead("r", l, "resid_post", Positions.list([2]))])
    res = run(eng, ids, patched, n=8)
    assert torch.equal(res.result["r"][0].float(), target)     # recomputed, not served from cache
    assert cached_tokens(res) == 0                             # salted: no prefix reuse at all
    assert res.output_ids != before.output_ids                 # the patch changed the continuation
    after = eng.execute([plain])[0]                            # same cache state as `before`
    assert after.output_ids == before.output_ids               # cache not polluted by the patch
    assert cached_tokens(after) == cached_tokens(before)


def test_large_capture_returns_through_the_store(eng, tokenizer):
    ids = encode(tokenizer, " ".join(["token"] * 300))
    prog = WireProgram(reads=[WireRead(f"r{l}", l, "resid_post", Positions.range(0, len(ids)))
                              for l in range(eng.spec.n_layers)])
    res = run(eng, ids, prog)
    assert not Path(res.meta["path"]).exists()                 # taken, and removed
    assert tuple(res.result[f"r{eng.spec.n_layers - 1}"].shape) == (len(ids), eng.spec.hidden_size)


def test_bad_program_is_reported_and_engine_survives(eng, tokenizer):
    ids = encode(tokenizer, "Hello")
    bad = WireProgram(reads=[WireRead("r", 0, "resid_post", Positions.range(0, 1))],
                      spec={**eng.spec.to_dict(), "hidden_size": 7})
    with pytest.raises(BackendError, match="compiled for hidden_size=7"):
        run(eng, ids, bad)
    ok = run(eng, ids, WireProgram(reads=[WireRead("r", 0, "resid_post", Positions.range(0, 1))]))
    assert tuple(ok.result["r"].shape) == (1, eng.spec.hidden_size)


def test_many_requests_in_one_batch(eng, tokenizer):
    spec = eng.spec
    reqs, targets = [], []
    for i in range(16):
        ids = encode(tokenizer, f"Request number {i} asks about topic {i * 3}.")
        t = bf16(torch.randn(spec.hidden_size))
        layer, pos = i % spec.n_layers, 1 + i % 4
        targets.append(t)
        reqs.append(BackendRequest(ids, WireProgram(
            ops=[WireOp(layer, "resid_post", Positions.list([pos]), "set", value=t)],
            reads=[WireRead("r", layer, "resid_post", Positions.list([pos]))]), max_new_tokens=3))
    for res, t in zip(eng.execute(reqs), targets):
        assert torch.equal(res.result["r"][0].float(), t)


def test_session_activation_patching_matches_oracle(eng, oracle, tokenizer):
    from witt.ir import Prompt, Run
    from witt.execute import Executor

    pairs = [("The Eiffel Tower is located in the city of", "The Colosseum is located in the city of"),
             ("The capital of France is the city of", "The capital of Italy is the city of"),
             ("My favourite fruit is the apple, which is", "My favourite fruit is the banana, which is")]
    pair = next(((a, b) for a, b in pairs
                 if len(encode(tokenizer, a)) == len(encode(tokenizer, b))), None)
    if pair is None:
        pytest.skip("no candidate prompt pair tokenizes to equal lengths for this model")

    spec = eng.spec

    def build(pins=None):
        p = Prompt("p", encode(tokenizer, pair[0]))
        q = Prompt("q", encode(tokenizer, pair[1]))
        prompts = {"p": p, "q": q}
        for (pid, l), value in (pins or {}).items():  # the oracle's own expert choice
            prompts[pid].patch(slice(0, len(prompts[pid])), l, "router_logits", "set", value)
        last, half = spec.n_layers - 1, at(spec, 0.5) + 1
        diff = [i for i, (x, y) in enumerate(zip(p.input_ids, q.input_ids)) if x != y]
        p.patch(diff, slice(0, half), "resid_post", "set", q.read(diff, slice(0, half), "resid_post"))
        wants = [p.read(-1, last, "final_norm"), p.read(slice(0, len(p)), at(spec, 0.7), "resid_post")]
        return prompts, wants, [Run("p", p.version, max_new_tokens=4)]

    pins = None
    if spec.moe_layers:
        prompts, _, _ = build()
        routes = [(pid, l) for pid in ("p", "q") for l in spec.moe_layers]
        got = Executor(oracle.spec, oracle).evaluate(prompts, [prompts[pid].read(slice(0, len(prompts[pid])), l, "router_logits")
                                               for pid, l in routes]).values
        pins = {k: strictly_ordered_bf16(v) for k, v in zip(routes, got)}
    prompts, wants, runs = build(pins)
    a = Executor(eng.spec, eng).evaluate(prompts, wants, runs)
    prompts2, wants2, runs2 = build(pins)
    b = Executor(oracle.spec, oracle).evaluate(prompts2, wants2, runs2)
    pv, qv = prompts["p"].version, prompts["q"].version
    assert [[s.key for s in st] for st in a.plan.stages] == [[("q", qv, None)], [("p", pv, None)]]
    for i, (x, y) in enumerate(zip(a.values, b.values)):
        close(f"session want {i}", x, y)
    assert len(a.outputs[("p", pv, None)]) == 4                     # it generated; tokens are compared elsewhere


def test_print_error_statistics():
    """Not a check: prints the measured bf16-vs-fp32 error, to calibrate tolerances."""
    worst = sorted(STATS, key=lambda s: s[1])[:8]
    print("\nworst cosine:", *(f"\n  {n:28s} cos {c:.5f} rel {r:.4f}" for n, c, r in worst))


# -- outputs and on-device transforms ------------------------------------------------

def test_logits_and_transforms_match_the_torch_backend(eng, torch32, tokenizer):
    """Logits rows and every plugin-side transform, against the fp32 torch backend
    (itself checked against transformers' own logits)."""
    ids = encode(tokenizer, PROMPT)
    spec, P, last = eng.spec, len(ids), eng.spec.n_layers - 1
    every, tail = Positions.range(0, P), Positions.range(P - 3, P)
    g = torch.Generator().manual_seed(7)
    basis = torch.linalg.qr(torch.randn(spec.hidden_size, 4, generator=g))[0].T.contiguous()
    toks = [5, 17, 1000]
    reads = [WireRead("logits", last, "logits", tail),
             WireRead("lp", last, "logits", every, transform=Transform.logprob(toks)),
             WireRead("gather", last, "logits", every, transform=Transform.gather(toks)),
             WireRead("proj", at(spec, 0.5), "resid_post", every, transform=Transform.project(basis)),
             WireRead("feat", at(spec, 0.5), "resid_post", every,
                      transform=Transform.features(random_sae(spec.hidden_size, g).encoder(range(16)))),
             WireRead("lens", at(spec, 0.6), "resid_post", every,
                      transform=Transform.lens(then=Transform.logprob(toks))),
             WireRead("lens_mid", at(spec, 0.6), "resid_mid", tail, transform=Transform.lens()),
             WireRead("topk", last, "logits", every, transform=Transform.topk(4)),
             WireRead("next", last, "logits", every, transform=Transform.next_logprob())]
    prog = WireProgram(reads=reads)
    prog = WireProgram(ops=natural_pins(torch32, ids, prog), reads=reads)
    a, b = run(eng, ids, prog).result, run(torch32, ids, prog).result
    for name in ("logits", "lp", "gather", "proj", "feat", "lens", "lens_mid"):
        assert torch.equal(a.positions(name), b.positions(name)), name
        close(name, a[name], b[name])
    close("topk values", a["topk"][:, :4], b["topk"][:, :4])            # indices may swap on ties
    assert torch.equal(a["topk"][:, 4:], a["topk"][:, 4:].round())
    assert a["lp"].dtype == torch.float32 and a["proj"].shape == (P, 4)
    nxt_a, nxt_b = a["next"][:-1, 0], b["next"][:-1, 0]
    assert torch.isnan(a["next"][-1, 0]) and torch.isnan(b["next"][-1, 0])  # nothing follows
    assert float((nxt_a - nxt_b).abs().max()) < 0.15 * max(1.0, float(nxt_b.abs().max()))


@pytest.mark.parametrize("temperature", [0.0, 0.5])
def test_next_logprob_during_generation_scores_the_sampled_tokens(eng, torch32, tokenizer, temperature):
    """The engine's own logprobs at generated positions are the logprobs of the
    tokens it sampled, under the model's distribution (not the tempered one it
    sampled from); teacher-forcing those tokens on the torch backend agrees."""
    from witt.transforms import Transform
    ids = encode(tokenizer, "Once upon a time")
    P, last, n = len(ids), eng.spec.n_layers - 1, 6
    prog = WireProgram(reads=[
        WireRead("next", last, "logits", Positions.range(P - 1, None), transform=Transform.next_logprob()),
        WireRead("logits", last, "logits", Positions.range(P - 1, None))])
    res = eng.execute([BackendRequest(ids, prog, max_new_tokens=n, sampling=Sampling(temperature))])[0]
    assert res.result.positions("next").tolist() == list(range(P - 1, P + n - 1))
    logp = torch.log_softmax(res.result["logits"].float(), -1)
    mine = logp[torch.arange(n), torch.tensor(res.output_ids)]
    assert float((res.result["next"][:, 0] - mine).abs().max()) < 0.05   # untempered, exactly
    if temperature:
        return      # a sampled path reaches low-probability tokens, where bf16 drift dominates
    replay = run(torch32, ids + res.output_ids, WireProgram(reads=[WireRead(
        "next", last, "logits", Positions.range(P - 1, P + n - 1),
        transform=Transform.next_logprob())])).result["next"][:, 0]
    assert float((replay - res.result["next"][:, 0]).abs().max()) < 0.15 * max(1.0, float(replay.abs().max()))


def test_a_logprob_only_program_stays_an_ordinary_request(eng, tokenizer):
    """Next-token logprobs need no plugin work: the request keeps CUDA graphs."""
    from witt.transforms import Transform
    ids = encode(tokenizer, "Count: one, two, three,")
    prog = WireProgram(reads=[WireRead("next", eng.spec.n_layers - 1, "logits",
                                       Positions.range(0, None), transform=Transform.next_logprob())])
    res = run(eng, ids, prog, n=4)
    assert "rid" not in res.meta                          # never went through the plugin
    assert res.result["next"].shape == (len(ids) + 3, 1)



def test_latent_feedback_matches_oracle(eng, oracle, tokenizer):
    """Continuous thoughts in the engine: embed[p] = final_norm[p − 1] for the first
    k generated inputs, exactly (a copy on the device), and the run tracks the oracle."""
    ids = encode(tokenizer, PROMPT)
    spec, P, k, n = eng.spec, len(ids), 3, 6
    last = spec.n_layers - 1
    reads = [WireRead("in", 0, "embed", Positions.range(P - 1, P + k)),
             WireRead("src", last, "final_norm", Positions.range(P - 1, P + k)),
             WireRead("post", at(spec, 0.5), "resid_post", Positions.range(0, None))]
    ops = [WireOp(0, "embed", Positions.range(P, P + k), "feedback", source=(last, "final_norm"))]
    prog = WireProgram(ops=ops + natural_pins(oracle, ids, WireProgram(ops=ops, reads=reads), n=n),
                       reads=reads)
    a, b = run(eng, ids, prog, n=n), run(oracle, ids, prog, n=n)
    assert torch.equal(a.result["in"][1:], a.result["src"][:-1])
    # The first k sampled tokens are placeholders (their inputs are replaced), so
    # states stay comparable until the first divergence after the thoughts.
    j = next((i for i, (x, y) in enumerate(zip(a.output_ids, b.output_ids)) if x != y and i >= k), n)
    close("post", a.result["post"][:P + j - 1], b.result["post"][:P + j - 1])
    close("fed", a.result["in"][1:], b.result["in"][1:])


def test_a_seed_fixes_the_sample(eng, tokenizer):
    ids = encode(tokenizer, "The Eiffel Tower is in the city of")
    other = encode(tokenizer, "Something else to sample alongside")

    def req(i, seed):
        return BackendRequest(i, WireProgram(), max_new_tokens=8, sampling=Sampling(1.0, seed=seed))

    if SERVING == "sglang" and not eng.deterministic:
        with pytest.raises(BackendError, match="deterministic"):
            eng.execute([req(ids, 7)])
        return
    a, b, _ = eng.execute([req(ids, 7), req(ids, 7), req(other, None)])
    alone = eng.execute([req(ids, 7)])[0]
    assert a.output_ids == b.output_ids == alone.output_ids


# -- generations that end, and conversations ------------------------------------------------

def a_token_in(out):
    """Of a generation's tokens, one it had not generated before (the first, if it repeats itself)."""
    return next((t for i, t in enumerate(out) if i >= 3 and t not in out[:i]), out[0])


def test_a_request_ends_at_its_stop_token(eng, tokenizer):
    ids, other = encode(tokenizer, PROMPT), encode(tokenizer, "One, two, three")
    P, l = len(ids), at(eng.spec, 0.5)
    reads = [WireRead("all", l, "resid_post", Positions.range(0, None)),
             WireRead("last", eng.spec.n_layers - 1, "logits", Positions.range(P, None),
                      transform=Transform.topk(2))]
    program = WireProgram(reads=reads)
    end = a_token_in(run(eng, ids, program, n=24).output_ids)
    for prog in (program, WireProgram()):                # instrumented, and an ordinary request
        a, b, c = eng.execute([BackendRequest(ids, prog, max_new_tokens=24, stop=(end,)),
                               BackendRequest(ids, prog, max_new_tokens=24),
                               BackendRequest(other, WireProgram(), max_new_tokens=3, stop=(end,))])
        assert end not in a.output_ids[:-1]              # it ends at the first one, which is its last
        assert a.output_ids[-1] == end or len(a.output_ids) == 24
        assert len(b.output_ids) == 24 and 1 <= len(c.output_ids) <= 3
        if prog is program:
            n = len(a.output_ids)
            assert a.result.positions("all").tolist() == list(range(P + n - 1))
            assert a.result.positions("last").tolist() == list(range(P, P + n - 1))
            assert b.result["all"].shape[0] == P + 23


def test_a_generation_that_may_end_is_watched_live(eng, model_name):
    import witt
    m, l = witt.load(model_name, engine=eng), at(eng.spec, 0.5)
    ps = m.prompts([PROMPT, "One, two, three"])
    end = a_token_in(ps[0].generate(24).token_ids)
    gg = ps.generate(24, stop=end)
    mon = witt.monitor(gg, h=lambda g: g[:][l].resid_post, n=lambda g: g[:][l].resid_post.norm(dim=-1))
    seen = {0: [], 1: []}
    for ev in mon:
        seen[ev.member].append((ev.token, ev["h"], ev["n"]))
    for i, g in enumerate(gg.generations):
        ids = g.token_ids
        assert ids[-1] in g.run.stop or len(ids) == 24
        assert [t for t, *_ in seen[i]] == ids[:-1] and mon.values["h"][i].shape == (len(ids) - 1, m.d_model)
        if len(ids) > 1:
            assert torch.equal(torch.stack([h for _, h, _ in seen[i]]).float(), mon.values["h"][i].float())
        assert torch.equal(g[:][l].resid_post.cpu(), mon.values["h"][i]) and not m.last.executed


def test_a_conversation_goes_on_without_computing_it_again(eng, model_name):
    import witt
    m, l = witt.load(model_name, engine=eng), at(eng.spec, 0.5)
    if getattr(m.tokenizer, "chat_template", None) is None:
        pytest.skip("no chat template")
    g = torch.Generator().manual_seed(0)
    c = m.chat([{"role": "user", "content": "Name the capital of Australia."}])
    v = torch.randn(m.d_model, generator=g)
    c[witt.GEN][l].resid_post += 0.1 * v / v.norm() * float(c[-1][l].resid_post.norm())
    first = c[:][l].resid_post.cpu()
    answer = c.generate(24, stop=True)
    states = answer[:][l].resid_post.cpu()
    d = c.add_assistant(answer)
    shared = next((i for i, (x, y) in enumerate(zip(c.token_ids + answer.token_ids[:-1], d.token_ids)) if x != y),
                  len(c) + len(states))
    if not m.spec.rope_by_length:
        assert torch.equal(d[:shared][l].resid_post.cpu(), torch.cat([first, states])[:shared])
        assert not m.last.executed                       # both were kept
    e = d.add_user("And of Peru?")
    new = m.prompt(e.token_ids)
    for r in e.edits:                                    # of the answer; the last is of what comes next
        if r.tokens.stop is not None:
            new[r.tokens.start:r.tokens.stop][l].resid_post += 0.1 * v / v.norm() * float(first[-1].float().norm())
    if m.spec.moe_layers:
        return                                           # (which experts a near-tie picks may differ)
    close("chat", e[:][l].resid_post.cpu(), new[:][l].resid_post.cpu())
    assert len(e.generate(8, stop=True).token_ids) <= 8
