"""Tensor parallelism: a serving engine (WITT_SERVING) across GPUs against the
single-GPU references.

Needs two GPUs: ``sbatch --gpus=2 ...`` (skipped otherwise).
"""
import pytest
import torch

from conftest import HAS_CUDA, SERVING, at, encode, everywhere, natural_pins, serving_backend
from witt.backends.base import BackendRequest
from witt.transforms import Transform
from witt.wire import Positions, WireOp, WireProgram, WireRead

pytestmark = pytest.mark.skipif(not HAS_CUDA or torch.cuda.device_count() < 2,
                                reason="needs two GPUs")
pytest.importorskip(SERVING)
PROMPT = "The capital of Australia is Canberra, and the capital of New Zealand is"


@pytest.fixture(scope="module")
def tp(model_name):
    backend = serving_backend(model_name, memory=0.4,
                              **({"tp_size": 2} if SERVING == "sglang" else {"tensor_parallel_size": 2}))
    yield backend
    backend.close()


def run(b, ids, prog, n=0):
    return b.execute([BackendRequest(ids, prog, max_new_tokens=n)])[0]


def close(name, a, b, cos=0.97, rel=0.15):
    a, b = a.float(), b.float()
    assert a.shape == b.shape, (name, a.shape, b.shape)
    c = torch.nn.functional.cosine_similarity(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), -1)
    r = float((a - b).norm() / b.norm().clamp_min(1e-6))
    assert float(c.min()) >= cos and r <= rel, f"{name}: min cos {float(c.min()):.4f}, rel {r:.4f}"


def test_captures_at_every_site_match_the_oracle(tp, oracle, tokenizer):
    ids = encode(tokenizer, PROMPT)
    prog = WireProgram(reads=everywhere(tp.spec, Positions.range(0, len(ids))))
    prog = WireProgram(ops=natural_pins(oracle, ids, prog), reads=prog.reads)
    a, b = run(tp, ids, prog).result, run(oracle, ids, prog).result
    assert set(a.reads) == set(b.reads)
    for name in b.reads:
        assert a[name].shape == b[name].shape, name           # sharded sites come back whole
        close(name, a[name], b[name])


def test_edits_across_the_shard_boundary(tp, oracle, tokenizer):
    """A head-sized slice of attn_z straddling the two ranks' columns, factors and
    numbers for features of all heads, an add on mlp_act, and a stream edit:
    each rank applies its part."""
    ids = encode(tokenizer, PROMPT)
    s, P = tp.spec, len(ids)
    half, dh = s.n_heads * s.head_dim // 2, s.head_dim
    g = torch.Generator().manual_seed(0)
    lz = next(l for l in range(s.n_layers) if s.missing(l, "attn_z") is None)
    ops = [WireOp(lz, "attn_z", Positions.range(0, P), "set", value=torch.zeros(dh),
                  cols=(half - dh // 2, half + dh // 2)),
           WireOp(at(s, 0.5), "resid_post", Positions.range(1, P), "add",
                  value=torch.randn(s.hidden_size, generator=g) * 2)]
    heads = [l for l in range(s.n_layers) if s.missing(l, "attn_z") is None]
    lh, width = heads[len(heads) // 2], s.n_heads * dh
    left = torch.rand(width, generator=g) > 0.3               # the features a put leaves alone
    numbers = torch.randn(width, generator=g)
    ops += [WireOp(lh, "attn_z", Positions.range(1, P), "mul", value=0.5 + torch.rand(width, generator=g)),
            WireOp(lh, "attn_z", Positions.list([2, 4]), "put", value=numbers.masked_fill(left, float("nan")))]
    lm = next((l for l in range(s.n_layers) if s.missing(l, "mlp_act") is None), None)
    if lm is not None:
        ops.append(WireOp(lm, "mlp_act", Positions.list([2, 3]), "add",
                          value=torch.randn(s.intermediate_size, generator=g)))
    reads = [WireRead("z", lz, "attn_z", Positions.range(0, P)),
             WireRead("heads", lh, "attn_z", Positions.range(0, P)),
             WireRead("post", at(s, 0.8), "resid_post", Positions.range(0, P))]
    prog = WireProgram(ops=ops, reads=reads)
    prog = WireProgram(ops=ops + natural_pins(oracle, ids, prog), reads=reads)
    a, b = run(tp, ids, prog).result, run(oracle, ids, prog).result
    assert torch.equal(a["z"][:, half - dh // 2:half + dh // 2].float(),
                       torch.zeros(P, dh))                     # set exactly, on both ranks' halves
    assert torch.equal(a["heads"][[2, 4]][:, ~left].float(), numbers[~left].bfloat16().float().expand(2, -1))
    close("z", a["z"], b["z"])
    close("heads", a["heads"], b["heads"])
    close("post", a["post"], b["post"])


def test_logits_and_transforms(tp, oracle, torch32, tokenizer):
    ids = encode(tokenizer, PROMPT)
    s, P, last = tp.spec, len(ids), tp.spec.n_layers - 1
    reads = [WireRead("logits", last, "logits", Positions.range(P - 2, P)),
             WireRead("lp", last, "logits", Positions.range(0, P), transform=Transform.logprob([5, 17])),
             WireRead("next", last, "logits", Positions.range(0, P), transform=Transform.next_logprob()),
             WireRead("lens", at(s, 0.6), "resid_post", Positions.range(0, P),
                      transform=Transform.lens(then=Transform.logprob([5, 17])))]
    prog = WireProgram(reads=reads)
    prog = WireProgram(ops=natural_pins(oracle, ids, prog), reads=reads)
    a, b = run(tp, ids, prog).result, run(torch32, ids, prog).result
    close("logits", a["logits"], b["logits"])
    close("lp", a["lp"], b["lp"])
    close("lens", a["lens"], b["lens"])                        # vocabulary-parallel head, gathered
    assert float((a["next"][:-1] - b["next"][:-1]).abs().max()) < 0.15 * float(b["next"][:-1].abs().max())


def test_decode_steering(tp, oracle, tokenizer):
    ids = encode(tokenizer, "I think the weather today is")
    s = tp.spec
    v = torch.randn(s.hidden_size, generator=torch.Generator().manual_seed(1)) * 20
    prog = WireProgram(ops=[WireOp(at(s, 0.35), "resid_post", Positions.range(len(ids), None), "add", value=v)],
                       reads=[WireRead("r", at(s, 0.5), "resid_post", Positions.range(0, None))])
    a, b = run(tp, ids, prog, n=8), run(oracle, ids, prog, n=8)
    clean = run(tp, ids, WireProgram(), n=8)
    assert a.output_ids != clean.output_ids
    k = next((i for i, (x, y) in enumerate(zip(a.output_ids, b.output_ids)) if x != y), 8)
    assert k >= 3
    close("steered", a.result["r"][:len(ids) + k - 1], b.result["r"][:len(ids) + k - 1])


def test_torch_backend_split_across_gpus(model_name, torch32, tokenizer):
    """Gradients for models too large for one GPU: layers spread over two."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from witt.backends.torch import TorchBackend
    from witt.core import arch
    # An explicit split: the first half of the layers on GPU 0, the rest and the
    # head on GPU 1 (a size-based map keeps a tiny model, mostly embeddings, whole).
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_name))
    prefix = arch.hf_layout(type(skeleton).__name__).layers + "."
    n = skeleton.config.get_text_config().num_hidden_layers
    # Module keys (accelerate hooks those modules to move their inputs); a tied LM
    # head stays with the embedding it shares a weight with.
    order = {name: i for i, (name, _) in enumerate(skeleton.named_modules())}
    tied = skeleton.config.get_text_config().tie_word_embeddings
    names = [k for k, _ in skeleton.named_parameters(remove_duplicate=False)] + \
            [k for k, _ in skeleton.named_buffers()]
    device_map = {}
    for name in names:
        if name.startswith(prefix):
            i = int(name[len(prefix):].split(".")[0])
            device_map[prefix + str(i)] = 0 if i < n // 2 else 1
        else:
            owner = name.rsplit(".", 1)[0]
            after = order[owner] > order[prefix + str(n - 1)]
            device_map[owner] = 0 if (owner == "lm_head" and tied) else int(after)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32,
                                                 attn_implementation="eager", device_map=device_map)
    tb = TorchBackend(model=model, dtype=torch.float32)
    devices = {p.device for p in tb.model.parameters()}
    assert len(devices) == 2, devices
    ids = encode(tokenizer, PROMPT)
    s, P, last = tb.spec, len(ids), tb.spec.n_layers - 1
    reads = [WireRead("post", at(s, 0.9), "resid_post", Positions.range(0, P)),
             WireRead("mlp", at(s, 0.8), "mlp_out", Positions.range(0, P)),
             WireRead("lp", last, "logits", Positions.list([P - 1]), transform=Transform.logprob([5]))]
    shift = torch.randn(s.hidden_size, generator=torch.Generator().manual_seed(4))
    v1 = torch.zeros(s.hidden_size, requires_grad=True)
    v2 = torch.zeros(s.hidden_size, requires_grad=True)

    def ops(v):                           # one edit on each GPU; the stream edit joins a component
        return [WireOp(at(s, 0.2), "resid_post", Positions.range(0, P), "add", value=v),
                WireOp(at(s, 0.8), "resid_mid", Positions.range(1, P), "add", value=shift)]

    a = run(tb, ids, WireProgram(ops=ops(v1), reads=reads)).result
    b = run(torch32, ids, WireProgram(ops=ops(v2), reads=reads)).result
    assert torch.allclose(a["post"].cpu(), b["post"].cpu(), atol=1e-4)
    assert torch.allclose(a["mlp"].cpu(), b["mlp"].cpu(), atol=1e-4)
    a["lp"].sum().backward()
    b["lp"].sum().backward()
    assert torch.allclose(v1.grad, v2.grad, atol=1e-4)
    tb.close()
