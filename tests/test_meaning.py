"""What a line of edits means (docs/guide.md §3), judged by a program that
knows nothing of witt: the checkpoint as transformers runs it, with plain
forward hooks, and every line run at once.

* An assignment gives the entries it names the numbers its right side has at
  that line; from then on they hold them.
* ``+=  -=  *=  /=`` change the entries they name while the model runs, at each
  layer and token as it comes: over several layers they add up, and they apply
  to whatever a later edit makes of the activation.
* Any other in-place function reads the numbers and assigns its result.
* An entry that a line does not name is left to the model.

witt's own oracle (``witt.backends.reference``) runs the edits a prompt has
recorded, so it cannot see a line that was recorded as something else. This
one is given the lines.

Engine from WITT_ENGINE: "torch", in float32, by default (each program goes
through the bytes an engine would get); or a serving engine, "sglang" or
"vllm", in the precision it has.
"""
import dataclasses
import os
import random

import pytest
import torch

import witt
from conftest import ORACLE_DEVICE, serving_args
from witt.wire import WireProgram

ENGINE = os.environ.get("WITT_ENGINE", "torch")
TEXT = "The Eiffel Tower is in the city of"


def as_bytes(request):
    """A request whose program was sent (one with a trainable value cannot be)."""
    if any(op.value is not None and op.value.requires_grad for op in request.program.ops):
        return request
    return dataclasses.replace(request, program=WireProgram.from_bytes(request.program.to_bytes()))


@pytest.fixture(scope="module")
def fm(model_name, request):
    if ENGINE == "torch":
        backend = request.getfixturevalue("torch32")
        run = backend.execute
        backend.execute = lambda requests, **kw: run([as_bytes(r) for r in requests], **kw)
        yield witt.load(model_name, engine=backend, dtype=torch.float32, device=ORACLE_DEVICE)
        del backend.execute
    else:
        from transformers import AutoConfig
        from witt.core.sites import ModelSpec
        if ModelSpec.from_hf_config(AutoConfig.from_pretrained(model_name)).moe_layers:
            pytest.skip("in bf16 a near-tied token goes to another expert than the judge's "
                        "(test_serving.py pins the experts)")
        model = witt.load(model_name, engine=ENGINE, engine_args=serving_args(0.4, engine=ENGINE),
                          grad_dtype=torch.float32)
        yield model
        model.engine.close()


# ---------------------------------------------------------------------------
# The judge
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def hf(model_name):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32, attn_implementation="eager").to(ORACLE_DEVICE).eval()


def layers_of(hf):
    inner = hf.model if hasattr(hf, "model") else hf.transformer
    return inner.layers if hasattr(inner, "layers") else inner.h


class Judge:
    """The activations after every layer of one prompt, a (tokens, layers,
    features) tensor, and the lines that changed it: (kind, the entries it
    names, the numbers it gives them), applied in order as the model runs.
    ``says``: the token the model finds likeliest after each."""

    def __init__(self, hf, ids):
        self.hf, self.ids, self.lines, self.kept = hf, list(ids), [], None

    def states(self) -> torch.Tensor:
        if self.kept is None:
            got, hooks = [], []

            def hook(l):
                def edit(module, args, out):
                    h = (out[0] if isinstance(out, tuple) else out).clone()
                    for kind, (t, layer, f), v in self.lines:
                        at = layer == l
                        if not bool(at.any()):
                            continue
                        now, v = h[0, t[at], f[at]], v[at]
                        h[0, t[at], f[at]] = v if kind == "=" else now + v if kind == "+" else now * v
                    got.append(h[0].float().cpu())
                    return (h, *out[1:]) if isinstance(out, tuple) else h
                return edit
            for l, layer in enumerate(layers_of(self.hf)):
                hooks.append(layer.register_forward_hook(hook(l)))
            with torch.no_grad():
                out = self.hf(torch.tensor([self.ids], device=ORACLE_DEVICE), use_cache=False)
            for h in hooks:
                h.remove()
            self.kept, self.says = torch.stack(got, 1), out.logits[0].argmax(-1).tolist()
        return self.kept

    def read(self, tokens, layers) -> torch.Tensor:
        """p[tokens][layers].resid_post"""
        return on_axis(self.states()[tokens], layers, 0 if isinstance(tokens, int) else 1)

    def line(self, tokens, layers, key, how, v) -> None:
        """x = p[tokens][layers].resid_post; x[key] ``how`` v"""
        line(self, tokens, layers, key, how, v)


def line(judges, tokens, layers, key, how, v) -> None:
    """x[key] ``how`` v, for x = p[tokens][layers].resid_post of one prompt, or of
    several (a list: x has them on its first axis). ``key``: an index, or a
    function that gives the part of a tensor."""
    each = [judges] if isinstance(judges, Judge) else judges
    n, L, d = each[0].states().shape
    grid = torch.arange(len(each) * n * L * d).view(-1, n, L, d)[:, tokens]
    grid = on_axis(grid, layers, 1 if isinstance(tokens, int) else 2)
    x = torch.stack([j.read(tokens, layers) for j in each])
    if judges is not each:
        grid, x = grid[0], x[0]
    part = key if callable(key) else lambda t: t[key]
    named, now = part(grid), part(x)
    if how == "clamp_":
        how, v = "=", now.clamp(*v)
    elif how == "self":
        how, v = "=", now * v[0] + v[1]
    elif how == "zero_":
        how, v = "=", 0.0
    v = torch.as_tensor(v, dtype=torch.float32)
    if how == "-=":
        v = -v
    if how == "/=":
        v = 1 / v
    v, named = torch.broadcast_to(v, named.shape).flatten().to(ORACLE_DEVICE), named.flatten()
    where = tuple(w.to(ORACLE_DEVICE) for w in (named // (L * d) % n, named // d % L, named % d))
    kind = {"=": "=", "+=": "+", "-=": "+", "*=": "*", "/=": "*"}[how]
    for i, judge in enumerate(each):
        mine = (named // (n * L * d) == i).to(ORACLE_DEVICE)
        judge.lines.append((kind, tuple(w[mine] for w in where), v[mine]))
        judge.kept = None


def on_axis(x, sel, axis):
    return x[(slice(None),) * axis + (sel,)]


def say(x, key, how, v) -> None:
    """The same line, on an activation."""
    if how == "=":
        x[key] = v
    elif how == "self":
        x[key] = x[key] * v[0] + v[1]
    elif how == "+=":
        x[key] += v
    elif how == "-=":
        x[key] -= v
    elif how == "*=":
        x[key] *= v
    elif how == "/=":
        x[key] /= v
    elif how == "zero_":
        x[key].zero_()
    elif how == "clamp_":
        x[key].clamp_(*v)


def agree(got, want) -> bool:
    """Equal up to what two implementations leave, in float32; or, of a serving
    engine, in bf16 (a line that is recorded as another one is off by as much
    as the numbers themselves)."""
    got, want = got.float(), want.float()
    if got.shape != want.shape:
        return False
    if ENGINE != "torch":
        return float((got - want).norm()) <= 0.1 * float(want.norm())
    return float((got - want).abs().max()) <= 1e-3 * max(1.0, float(want.abs().max()))


# ---------------------------------------------------------------------------
# Random programs
# ---------------------------------------------------------------------------

BASIC, PICKED = ("whole", "one", "run", "step"), ("list", "mask")       # torch: a view; a copy


def on_places(rnd, n):
    """Tokens, or layers: one, a run, a list."""
    kind = rnd.choice(["one", "one", "run", "all", "list"])
    if kind == "one":
        return rnd.randrange(n)
    if kind == "all":
        return slice(None)
    if kind == "run":
        a = rnd.randrange(n - 1)
        return slice(a, rnd.randrange(a + 2, n + 1))
    return sorted(rnd.sample(range(n), rnd.randrange(2, 4)))


def on_features(rnd, d, kinds):
    kind = rnd.choice(kinds)
    if kind == "whole":
        return slice(None)
    if kind == "one":
        return rnd.randrange(d)
    if kind == "run":
        a = rnd.randrange(d - 9)
        return slice(a, a + rnd.randrange(1, 9))
    if kind == "step":
        return slice(rnd.randrange(4), None, rnd.randrange(2, 5))
    picked = sorted(rnd.sample(range(d), rnd.randrange(1, 40)))
    if kind == "list":
        return picked
    mask = torch.zeros(d, dtype=torch.bool)
    mask[picked] = True
    return mask


def random_line(rnd, n, L, d, size, prompts=None):
    """(tokens, layers, key, how, v); ``prompts``: how many a group has."""
    tokens, layers = on_places(rnd, n), on_places(rnd, L)
    how = rnd.choice(["=", "=", "self", "self", "+=", "-=", "*=", "/=", "zero_", "clamp_"])
    features = on_features(rnd, d, BASIC if how in ("zero_", "clamp_") else BASIC + PICKED)
    grid = on_axis(torch.zeros(n, L, d)[tokens], layers, 0 if isinstance(tokens, int) else 1)
    if prompts is not None:
        grid = grid.expand(prompts, *grid.shape)
    key = [slice(None)] * (grid.dim() - 1)
    if key and rnd.random() < 0.4:                                     # narrower, inside the index
        i = rnd.randrange(len(key))
        key[i] = rnd.choice([rnd.randrange(grid.shape[i]), slice(0, None, 2), slice(1, None)])
    key = (Ellipsis, features) if all(k == slice(None) for k in key) and rnd.random() < 0.5 else (*key, features)
    return tokens, layers, key, how, random_value(rnd, grid[key].shape, how, size)


def random_value(rnd, shape, how, size):
    g = torch.Generator().manual_seed(rnd.randrange(1 << 30))

    def value(scale):
        kind = rnd.choice(["number", "one for all", "one each"])
        if kind == "number" or not shape:
            return round(rnd.uniform(0.3, 1.5), 3) * scale
        return torch.randn(shape if kind == "one each" else shape[-1:], generator=g) * scale
    if how == "clamp_":
        return (-0.5 * size, 0.5 * size)
    if how == "self":
        return (rnd.choice([0.5, 2.0, -1.0]), value(size))
    if how in ("*=", "/="):
        v = value(1.0)
        return v.abs() + 0.5 if isinstance(v, torch.Tensor) else v
    return 0.0 if how == "zero_" else value(size)


@pytest.mark.parametrize("seed", range(48))
def test_random_lines_mean_what_they_say(fm, hf, seed):
    rnd = random.Random(seed)
    ids = [rnd.randrange(5, 200) for _ in range(rnd.randrange(4, 8))]
    p, judge = fm.prompt(ids), Judge(hf, ids)
    n, L, d = judge.states().shape
    size = float(judge.states().abs().mean())
    said = []
    for _ in range(rnd.randrange(3, 7)):
        tokens, layers, key, how, v = random_line(rnd, n, L, d, size)
        said.append(f"p[{tokens}][{layers}].resid_post[{key}] {how}")
        say(p[tokens][layers].resid_post, key, how, v)
        judge.line(tokens, layers, key, how, v)
        if rnd.random() < 0.3:                                         # looking in between changes nothing
            t, l = on_places(rnd, n), on_places(rnd, L)
            assert agree(p[t][l].resid_post.cpu(), judge.read(t, l)), said
    assert agree(p[:][:].resid_post.cpu(), judge.states()), said


@pytest.mark.parametrize("seed", range(24))
def test_random_lines_on_a_group(fm, hf, seed):
    """x = g[:][tokens][layers].resid_post has the prompts on its first axis."""
    rnd = random.Random(500 + seed)
    n = rnd.randrange(4, 7)
    ids = [[rnd.randrange(5, 200) for _ in range(n)] for _ in range(rnd.choice([1, 2, 3]))]
    g, judges = fm.prompts(ids), [Judge(hf, i) for i in ids]
    _, L, d = judges[0].states().shape
    size, said = float(judges[0].states().abs().mean()), []
    for _ in range(rnd.randrange(2, 6)):
        tokens, layers, key, how, v = random_line(rnd, n, L, d, size, len(ids))
        said.append(f"g[:][{tokens}][{layers}].resid_post[{key}] {how}")
        say(g[:][tokens][layers].resid_post, key, how, v)
        line(judges, tokens, layers, key, how, v)
    for p, judge in zip(g.prompts, judges):
        assert agree(p[:][:].resid_post.cpu(), judge.states()), said


#: Views of a (..., features) tensor, as torch has them.
VIEWS = {
    "permute": lambda x: x.permute(-1, *range(x.dim() - 1)), "reshape": lambda x: x.reshape(-1),
    "flatten": lambda x: x.flatten(0, 1), "None": lambda x: x[None], "movedim": lambda x: x.movedim(-1, 0),
    "unflatten": lambda x: x.unflatten(-1, (2, -1)), "select": lambda x: x.select(-1, 3),
    "narrow": lambda x: x.narrow(-1, 2, 9), "unbind": lambda x: x.unbind(-1)[4], "chunk": lambda x: x.chunk(2, -1)[1],
    "split": lambda x: x.split(2, 0)[0], "detach": lambda x: x.detach(), "step": lambda x: x[..., 1::3],
    "diagonal": lambda x: x.diagonal(dim1=-2, dim2=-1), "one": lambda x: x[..., 7], "run": lambda x: x[1:, ..., 4:12],
}


def random_index(rnd, shape, kinds):
    """An index of a tensor of this shape: up to all of its axes, one list or mask at most."""
    key = []
    for n in shape[:rnd.randrange(1, len(shape) + 1)]:
        kind = rnd.choice(kinds)
        if kind in PICKED and any(isinstance(k, (list, torch.Tensor)) for k in key):
            kind = "whole"
        if kind == "one":
            key.append(rnd.randrange(-n, n))
        elif kind in PICKED:
            picked = sorted(rnd.sample(range(n), rnd.randrange(1, min(n, 6) + 1)))
            mask = torch.zeros(n, dtype=torch.bool)
            mask[picked] = True
            key.append(picked if kind == "list" else mask)
        elif kind == "run":
            a = rnd.randrange(n)
            key.append(slice(a, rnd.randrange(a, n) + 1))
        else:
            key.append(slice(None) if kind == "whole" else slice(rnd.randrange(min(n, 3)), None, 2))
    return tuple(key) if len(key) > 1 or rnd.random() < 0.5 else key[0]


@pytest.mark.parametrize("seed", range(48))
def test_random_lines_through_views(fm, hf, seed):
    """y = a view of a view of x, y[index] op= v: the entries torch says it names."""
    rnd = random.Random(900 + seed)
    ids = [rnd.randrange(5, 200) for _ in range(rnd.randrange(4, 7))]
    p, judge = fm.prompt(ids), Judge(hf, ids)
    n, L, d = judge.states().shape
    size, said = float(judge.states().abs().mean()), []
    for _ in range(rnd.randrange(2, 5)):
        a, b = rnd.randrange(n - 1), rnd.randrange(L - 1)
        tokens, layers = slice(a, rnd.randrange(a + 2, n + 1)), slice(b, rnd.randrange(b + 2, L + 1))
        names = [rnd.choice(list(VIEWS)) for _ in range(rnd.choice([1, 1, 2]))]
        try:                                                           # some do not follow each other in torch
            y = grid = torch.zeros(n, L, d)[tokens][:, layers]
            for name in names:
                y = VIEWS[name](y)
            assert y.numel() and y.untyped_storage()._cdata == grid.untyped_storage()._cdata
        except (RuntimeError, IndexError, AssertionError):
            continue
        how = rnd.choice(["=", "self", "+=", "-=", "*=", "/=", "zero_", "clamp_"])
        key = random_index(rnd, y.shape, BASIC if how in ("zero_", "clamp_") else BASIC + PICKED) if y.dim() else ...
        v = random_value(rnd, y[key].shape, how, size)

        def view(t):
            for name in names:
                t = VIEWS[name](t)
            return t
        said.append(f"{'.'.join(names)} of p[{tokens}][{layers}].resid_post, [{key}] {how}")
        say(view(p[tokens][layers].resid_post), key, how, v)
        judge.line(tokens, layers, lambda t: view(t)[key], how, v)
    assert agree(p[:][:].resid_post.cpu(), judge.states()), said


def in_dtype(dtype, v):
    if isinstance(v, tuple):
        return tuple(in_dtype(dtype, a) for a in v)
    return v.to(dtype) if isinstance(v, torch.Tensor) else v


@pytest.mark.parametrize("computed", [False, True], ids=["to compute", "computed"])
@pytest.mark.parametrize("seed", range(32))
def test_random_lines_on_a_value(fm, seed, computed):
    """A value computed from activations is a tensor like any other: what changes it in
    place, also through a view of it, a view of that, and which of them show it."""
    rnd = random.Random(1300 + seed)
    p = fm.prompt([rnd.randrange(5, 200) for _ in range(rnd.randrange(4, 7))])
    x = p[1:][0:3].resid_post * 1.5
    t = x.cpu().clone() if computed else (p[1:][0:3].resid_post.cpu() * 1.5).clone()
    size, handles, said = float(t.abs().mean()), [("x", x, t)], []
    for i in range(rnd.randrange(3, 8)):
        name, y, z = rnd.choice(handles)
        view = rnd.choice(list(VIEWS))
        try:
            z2 = VIEWS[view](z)
            assert z2.numel() and z2.dim() and z2.untyped_storage()._cdata == t.untyped_storage()._cdata
        except (RuntimeError, IndexError, AssertionError):
            pass
        else:
            name, y, z = f"{name}.{view}", VIEWS[view](y), z2
            handles.append((name, y, z))
            if rnd.random() < 0.3:
                y.cpu()                                                # looked at: its numbers are kept
        how = rnd.choice(["=", "self", "+=", "-=", "*=", "/=", "zero_", "clamp_", "whole"])
        key = random_index(rnd, z.shape, BASIC if how in ("zero_", "clamp_") else BASIC + PICKED)
        v = random_value(rnd, z.shape if how == "whole" else z[key].shape, "+=" if how == "whole" else how, size)
        v = in_dtype(z.dtype, v)
        said.append(f"{name}[{key}] {how}")
        if how == "whole":
            y += v
            z += v
        else:
            say(y, key, how, v)
            say(z, key, how, v)
    for name, y, z in handles:
        assert y.dtype == z.dtype and agree(y.cpu(), z), (name, said)
    assert p.version == 0


def test_a_value_of_a_group_changed_in_place(fm):
    """It has the prompts on its first axis; so has what it is changed to."""
    g = fm.prompts([[5, 6, 7, 8], [9, 10, 11, 12]])
    for computed in (False, True):
        y = g[:][:][2].resid_post[..., [5, 9]]
        t = (y if computed else g[:][:][2].resid_post[..., [5, 9]]).cpu().clone()
        y += 1
        y[1, 0] *= 2
        t += 1
        t[1, 0] *= 2
        assert torch.allclose(y[0].cpu(), t[0]) and torch.allclose(y[1].cpu(), t[1]) and torch.allclose(y.cpu(), t)


# ---------------------------------------------------------------------------
# The rules one by one
# ---------------------------------------------------------------------------

@pytest.fixture()
def two(fm, hf):
    """The same prompt twice: witt's, and the judge's."""
    ids = fm.prompt(TEXT).token_ids
    return fm.prompt(ids), Judge(hf, ids)


def vector(fm, seed=0):
    return torch.randn(fm.d_model, generator=torch.Generator().manual_seed(seed))


def same_everywhere(p, judge) -> bool:
    return agree(p[:][:].resid_post.cpu(), judge.states())


def test_an_assignment_over_several_layers_gives_each_the_value_that_was_read(fm, two):
    """x = x + v: at each layer what was read there, plus v; the change of a lower
    layer does not come on top. x += v: at each layer, whatever arrives, plus v."""
    (p, judge), v, where = two, vector(fm), slice(1, 4)
    p[3][where].resid_post = p[3][where].resid_post + v
    judge.line(3, where, ..., "self", (1.0, v))
    assert same_everywhere(p, judge)
    q = fm.prompt(p.token_ids)
    q[3][where].resid_post += v
    other = Judge(judge.hf, judge.ids)
    other.line(3, where, ..., "+=", v)
    assert same_everywhere(q, other) and not agree(p[:][:].resid_post.cpu(), other.states())


@pytest.mark.parametrize("expr", ["x + v", "x * 2", "-x", "0.5 * x + v", "v - x", "x / 4", "x", "x.clone()", "x.detach()",
                                  "x.float()", "x[...]", "x.cpu() + v"])
def test_what_was_assigned_stays_when_a_lower_layer_changes(fm, two, expr):
    """However the right side is written, x itself included: the entries hold the
    numbers it had at that line."""
    (p, judge), v, w = two, vector(fm), vector(fm, 1)
    p[3][2].resid_post = eval(expr, {"x": p[3][2].resid_post, "v": v})
    held = eval(expr, {"x": judge.read(3, 2), "v": v})
    p[1][0].resid_post = w
    judge.line(3, 2, ..., "=", held)
    judge.line(1, 0, ..., "=", w)
    assert agree(p[3][2].resid_post.cpu(), held) and same_everywhere(p, judge)


def test_what_is_changed_in_place_follows_a_lower_layer(fm, two):
    (p, judge), v, w = two, vector(fm), vector(fm, 1)
    p[3][2].resid_post *= 0.5
    p[3][2].resid_post += v
    p[1][0].resid_post = w
    judge.line(3, 2, ..., "*=", 0.5)
    judge.line(3, 2, ..., "+=", v)
    judge.line(1, 0, ..., "=", w)
    assert same_everywhere(p, judge)


FIVE = (..., 5)                                                        # feature 5, of every token and layer
#: Statements on x = p[:][1:4].resid_post, a (tokens, layers, features) tensor: the key of the
#: entries each one names, and what it does to them ("half": a vector of 0.5 and 1 in turns).
NAMED = {
    "x[:, :, 5] = 0.0": (FIVE, "=", 0.0),
    "x[..., 5].zero_()": (FIVE, "=", 0.0),
    "x[..., 5] += 1.0": (FIVE, "+=", 1.0),
    "x[..., 5].mul_(3)": (FIVE, "*=", 3.0),
    "x[2][1][5] = 2.0": ((2, 1, 5), "=", 2.0),
    "x[2][1][5].fill_(2.0)": ((2, 1, 5), "=", 2.0),
    "x[..., [5, 9]] = 0.0": ((..., [5, 9]), "=", 0.0),
    "x[..., [5, 6, 7]] = 1.0": ((..., [5, 6, 7]), "=", 1.0),
    "x[..., [5, 9]] *= 0.5": ((..., [5, 9]), "*=", 0.5),
    "x[..., [5, 9]] -= u": ((..., [5, 9]), "-=", torch.tensor([1.0, 2.0])),
    "x[..., mask] = 0.0": ((..., [1, 2, 7]), "=", 0.0),
    "x[..., mask] /= 2": ((..., [1, 2, 7]), "/=", 2.0),
    "x[::2] = 0.0": (slice(None, None, 2), "=", 0.0),
    "x[1::2].zero_()": (slice(1, None, 2), "=", 0.0),
    "x[:, ::2] += 1.0": ((slice(None), slice(None, None, 2)), "+=", 1.0),
    "x[..., ::50] = 0.0": ((..., slice(None, None, 50)), "=", 0.0),
    "x[first] = 0.0": ([0, 3], "=", 0.0),
    "x[[1, 2], 0, [5, 9]] = 3.0": (([1, 2], 0, [5, 9]), "=", 3.0),
    "x[[1, 1]] = 0.5": ([1], "=", 0.5),
    "x[2, :, [5, 9]] = pairs": ((2, slice(None), [5, 9]), "=", torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])),
    "x.permute(2, 0, 1)[5] = 0.0": (FIVE, "=", 0.0),
    "x.permute(2, 0, 1)[5] += 1.0": (FIVE, "+=", 1.0),
    "x.unbind(-1)[5].zero_()": (FIVE, "=", 0.0),
    "x.select(-1, 5).mul_(2)": (FIVE, "*=", 2.0),
    "x.masked_fill_(mask, 0.0)": ((..., [1, 2, 7]), "=", 0.0),
    "x.index_fill_(2, torch.tensor([5, 9]), 2.0)": ((..., [5, 9]), "=", 2.0),
    "x.index_copy_(2, torch.tensor([5]), 2 * x[..., 5:6].cpu())": (FIVE, "self", (2.0, 0.0)),
    "x *= half": (..., "*=", "half"),
    "x /= half": (..., "/=", "half"),
    "x.neg_()": (..., "*=", -1.0),
    "x.permute(2, 0, 1).mul_(2)": (..., "*=", 2.0),
    "x.reshape(-1).add_(1.0)": (..., "+=", 1.0),
    "x[...] = x": (..., "self", (1.0, 0.0)),
    "x[..., 5] = x[..., 5]": (FIVE, "self", (1.0, 0.0)),
    "x[..., [5, 9]] = x[..., [5, 9]]": ((..., [5, 9]), "self", (1.0, 0.0)),
    "x.data += 1.0": (..., "+=", 1.0),
    "x[..., 5].clamp_(0.0, 0.1)": (FIVE, "clamp_", (0.0, 0.1)),
}


@pytest.mark.parametrize("stmt", list(NAMED))
def test_a_line_changes_the_entries_it_names_and_no_other(fm, two, stmt):
    """At several layers at once, and then with a change of a lower layer: an entry
    the line does not name is what the model makes of it."""
    p, judge = two
    key, how, v = NAMED[stmt]
    d, n = fm.d_model, len(p)
    half = torch.ones(d)
    half[::2] = 0.5
    v = half if isinstance(v, str) else v
    env = {"mask": torch.zeros(d, dtype=torch.bool), "first": torch.zeros(n, dtype=torch.bool), "half": half,
           "u": torch.tensor([1.0, 2.0]), "pairs": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), "torch": torch}
    env["mask"][[1, 2, 7]] = True
    env["first"][[0, 3]] = True
    exec(stmt, {**env, "x": p[:][1:4].resid_post})
    judge.line(slice(None), slice(1, 4), key, how, v)
    assert same_everywhere(p, judge)
    w = vector(fm, 1)
    p[1][0].resid_post = w
    judge.line(1, 0, ..., "=", w)
    assert same_everywhere(p, judge)


def test_a_computed_mask_names_the_entries_it_marked_at_that_line(fm, two):
    p, judge = two

    def at(tokens, layers):
        """The activation, and its numbers: the judge's (of an engine, its own: bf16
        moves an entry across the threshold here and there)."""
        x = p[tokens][layers].resid_post
        return x, judge.read(tokens, layers) if ENGINE == "torch" else x.cpu().float()
    x, now = at(slice(None), slice(1, 4))
    x[x > 0.1] = 0.0
    judge.line(slice(None), slice(1, 4), now > 0.1, "=", 0.0)
    assert same_everywhere(p, judge)
    x, now = at(slice(None), slice(1, 4))
    x[x < -0.05] *= 2                                                  # in place: at each layer, as it comes
    judge.line(slice(None), slice(1, 4), now < -0.05, "*=", 2.0)
    assert same_everywhere(p, judge)
    x, now = at(slice(None), 2)
    x[x < 0] = 0.25
    judge.line(slice(None), 2, now < 0, "=", 0.25)
    x, now = at(4, 1)
    x.masked_fill_(x < 0, 1.0)
    judge.line(4, 1, now < 0, "=", 1.0)
    p[1][0].resid_post = vector(fm, 1)
    judge.line(1, 0, ..., "=", vector(fm, 1))
    assert same_everywhere(p, judge)


def winner(x, i: int):
    """argmax of a vector still to be computed, with entry i ahead by more than bf16 can hide."""
    return (x + 50 * torch.nn.functional.one_hot(torch.tensor(i), x.shape[0])).argmax()


def test_a_computed_index_is_the_number_it_is(fm, two):
    """x[..., i] with i still to be computed: a view, as with the number."""
    p, judge = two
    j, k = judge.read(0, 1).topk(2).indices.tolist()
    i, x = winner(p[0][1].resid_post, j), p[:][1:4].resid_post
    x[..., i] += 1.0
    judge.line(slice(None), slice(1, 4), (..., j), "+=", 1.0)
    x[..., i - 1].mul_(3.0)
    judge.line(slice(None), slice(1, 4), (..., j - 1), "*=", 3.0)
    x[..., k] -= 50.0
    x[..., p[0][1].resid_post.argmin()] = 0.5                          # of the prompt as it is now: k
    judge.line(slice(None), slice(1, 4), (..., k), "=", 0.5)
    x[winner(p[:, 2].resid_post[:, 0], 4)] *= 0.5                      # a token
    judge.line(slice(None), slice(1, 4), 4, "*=", 0.5)
    assert p.version == 5 and same_everywhere(p, judge)


def test_reading_at_a_computed_index_waits(fm, calls):
    """x[i] with i still to be computed runs nothing at that line, and one run gives all."""
    ps = [fm.prompt([5 + i, 6, 7, 8]) for i in range(4)]
    best = [p[-1].logits[p[-1].logits.argmax()] for p in ps]
    best += [p[-1].logits.log_softmax(-1)[p[-1].logits.argmax()] for p in ps]
    assert calls == [] and all(b.shape == () for b in best)
    rows = [p[-1].logits.cpu() for p in witt.compute(*best) and ps]
    assert calls == [4]
    assert torch.allclose(torch.stack(best[:4]).cpu(), torch.stack([r.max() for r in rows]))
    assert torch.allclose(torch.stack(best[4:]).cpu(), torch.stack([r.log_softmax(-1).max() for r in rows]), atol=1e-5)


def test_a_copy_is_a_value(fm, two):
    """What torch copies (a list of features) is a value of its own: assigning it is
    assigning numbers. x[key] op= v is the one line that changes x[key] in place."""
    p, judge = two
    x, v = p[:][1:4].resid_post, torch.tensor([1.0, 2.0])
    y = x[..., [5, 9]]
    y *= 2
    assert p.version == 0                                              # as in torch: a copy was changed
    x[..., [5, 9]] = y
    judge.line(slice(None), slice(1, 4), (..., [5, 9]), "self", (2.0, 0.0))
    assert same_everywhere(p, judge)
    key = (..., [5, 9])
    y = x[key]
    y += v
    v.zero_()                                                          # y was made from what v held then
    x[key] = y
    judge.line(slice(None), slice(1, 4), key, "+=", torch.tensor([1.0, 2.0]))
    assert same_everywhere(p, judge)
    y = x[key]
    y += 1.0
    y.clamp_(0.0, 1.0)                                                 # a function of the numbers: read
    x[key] = y
    judge.line(slice(None), slice(1, 4), key, "=", (judge.read(slice(None), slice(1, 4))[key] + 1).clamp(0, 1))
    assert same_everywhere(p, judge)


def test_an_index_after_the_module(fm, two):
    """p[tokens, layers, module, index]: all of it in one pair of brackets."""
    p, judge = two
    p[3, 1:3, "resid_post", :, 7] = 1.0
    judge.line(3, slice(1, 3), (slice(None), 7), "=", 1.0)
    p[3, 2, "resid_post", 8] += 1.0
    judge.line(3, 2, 8, "+=", 1.0)
    p[2:5, 1, "resid_post", :, [5, 9]] *= 2
    judge.line(slice(2, 5), 1, (slice(None), [5, 9]), "*=", 2.0)
    assert same_everywhere(p, judge)


def test_a_line_is_one_edit_of_the_tokens_and_layers_it_names(fm, calls):
    """However it is written: what is before it stays known, without a run."""
    p = fm.prompt(TEXT)
    p[:][:].resid_post.cpu()
    x = p[:][1:4].resid_post
    for stmt in ("x[4:, 1:, [5, 9]] = 0.0", "x[4:, 1:].permute(2, 0, 1)[[5, 9]] += 1.0", "x[4:, 1:, ::3] *= 2.0",
                 "x.movedim(2, 0)[5, 4:, 1:] = 0.0", "x[4:].index_fill_(2, torch.tensor([3, 5]), 1.0)"):
        exec(stmt, {"x": x, "torch": torch})
    assert p.version == 5
    calls.clear()
    p[:4][:].resid_post.cpu(), p[:][0].resid_post.cpu()
    assert calls == []


def test_numbers_of_another_dtype(fm):
    """An activation takes them: the engine casts what is written there. A value
    refuses them where torch does, and at that line, computed or not."""
    p, v, mask = fm.prompt(TEXT), torch.randn(2, dtype=torch.float64), torch.zeros(fm.d_model, dtype=torch.bool)
    mask[[5, 9]] = True
    p[:][2].resid_post[..., [5, 9]] = v
    assert agree(p[3][2].resid_post[[5, 9]].cpu(), v)
    for computed in (False, True):
        y = p[:][1].resid_post * 1.5
        t = (p[:][1].resid_post * 1.5).cpu().clone()
        if computed:
            y.cpu()
        for key in ([5, 9], mask):
            for x in (t, y):
                with pytest.raises(RuntimeError, match="dtypes match"):
                    x[..., key] = v
        for x in (t, y):
            x[..., 5:7] = v                                            # a view: torch casts
            x[..., [5, 9]] = v.to(x.dtype)
            x[..., mask] = torch.tensor(0.5, dtype=torch.float64)      # one number
            x[..., [1, 2]] += v
        assert agree(y.cpu(), t)


def test_an_edit_keeps_no_more_than_it_sets(fm):
    """A mask, or a view with no address, is worked out on a tensor of the whole
    place; the prompt keeps the part of it that the edit is."""
    p = fm.prompt(TEXT)
    x = p[:][1:4].resid_post
    where = torch.zeros(x.shape, dtype=torch.bool)
    where[4, 1, 3] = True
    x[where] = 0.0
    x.permute(2, 1, 0)[5, 0, 3] = 1.0
    x.view(-1)[:5] = 2.0
    x[[0, 5], 0, 3] = 3.0
    values = [patch.value.tensor for patch in p._ir_prompt.patches]
    assert [v.numel() for v in values] == [1, 1, 5, 1]
    assert all(v.untyped_storage().nbytes() == v.numel() * v.itemsize for v in values)


@pytest.mark.parametrize("stmt", [
    "x += v", "x -= v", "x.add_(v, alpha=2)", "x *= v", "x /= v", "x[...] = v", "x[..., 5:7] -= v[:2]", "x[..., 5] += v[0]",
    "x[..., [5, 9]] += v[:2]", "x[..., [5, 9]] /= v[:2]", "x[..., [5, 9]] = v[:2]", "x.T[5] *= v[0]", "x[..., mask] -= v[:3]"])
def test_a_trainable_value_is_read_when_the_model_runs(fm, stmt):
    """The line is written once, and an optimizer steps v: every later run, and its
    gradient, is that of the same line with v as it is by then."""
    mask = torch.zeros(fm.d_model, dtype=torch.bool)
    mask[[1, 2, 7]] = True
    p, v = fm.prompt(TEXT), (1.5 + vector(fm).clamp(-1, 1)).requires_grad_()
    exec(stmt, {"x": p[:, 2].resid_post, "v": v, "mask": mask})
    for _ in range(2):
        q, u = fm.prompt(p.token_ids), v.detach().clone().requires_grad_()
        exec(stmt, {"x": q[:, 2].resid_post, "v": u, "mask": mask})
        v.grad = None
        loss, want = p[-1].logits.float().pow(2).mean(), q[-1].logits.float().pow(2).mean()
        loss.backward()
        want.backward()
        assert torch.allclose(loss.detach().cpu(), want.detach().cpu())
        assert float(u.grad.abs().sum()) > 0 and torch.allclose(v.grad, u.grad, rtol=1e-4)
        with torch.no_grad():
            v += 0.5


def test_what_is_not_recorded_is_refused(fm):
    """No line that changes a tensor passes without an effect."""
    p = fm.prompt(TEXT)
    x = p[:, 2].resid_post
    for y in (x, x * 2):
        with pytest.raises(TypeError, match="change each of them"):
            torch._foreach_add_([y], 1.0)
    assert p.version == 0


def test_nan_is_not_a_number_to_assign(fm):
    """It marks the features an edit leaves alone; of a whole activation it is a number like others."""
    p = fm.prompt(TEXT)
    x = p[:, 2].resid_post
    for bad in (float("nan"), torch.tensor([1.0, float("nan")])):
        with pytest.raises(ValueError, match="NaN"):
            x[..., [5, 9]] = bad
    assert p.version == 0
    if ENGINE == "torch":                                              # an engine has to sample a token after it
        x[..., 5] = float("nan")
        assert x.isnan().cpu().nonzero()[:, 1].tolist() == [5] * len(p)


def as_said(hf, ids, gen, tokens, layers, *lines) -> bool:
    """A generation, as the judge has it given its tokens: their activations, and
    (in float32) that each of them is the likeliest."""
    out = gen.token_ids
    judge = Judge(hf, ids + out[:-1])
    for key, how, v in lines:
        judge.line(tokens, layers, key, how, v)
    return agree(gen[:][:].resid_post.cpu(), judge.states()[len(ids):]) and (
        ENGINE != "torch" or out == judge.says[len(ids) - 1:])


def test_edits_of_tokens_to_come(fm, hf):
    """An in-place change of every token is one of the tokens a generation adds, by
    a number or a vector, of the whole activation or of some of its features."""
    ids, v, half = fm.prompt(TEXT).token_ids, 4 * vector(fm), torch.ones(fm.d_model)
    half[::3] = 0.5
    p = fm.prompt(ids)
    x = p[witt.ALL][1:3].resid_post
    x *= half
    x += v
    x[..., [2, 5]] = 0.0
    x[..., 7] *= 2
    assert as_said(hf, ids, p.generate(6), slice(None), slice(1, 3),
                   (..., "*=", half), (..., "+=", v), ((..., [2, 5]), "=", 0.0), ((..., 7), "*=", 2.0))


def test_edits_of_generated_tokens_alone(fm, hf):
    """p[witt.GEN] can only be edited: the same lines, on some of its features too."""
    ids, v = fm.prompt(TEXT).token_ids, 4 * vector(fm)
    mask = torch.zeros(fm.d_model, dtype=torch.bool)
    mask[[1, 2, 7]] = True
    p = fm.prompt(ids)
    x = p[witt.GEN][1:3].resid_post
    x += v
    x[..., 5] *= 2
    x[..., [2, 5]] = 3.0
    x[..., mask] += 1.0
    x[..., 8].zero_()
    x[:, 1, ::2] *= 0.5                                                # layer 2, every other feature
    x.masked_fill_(mask, 0.25)
    assert p.version == 7                                              # one edit a line
    q = fm.prompt(ids)
    j = 11
    x[..., winner(q[0][1].resid_post, j)] += 1.5                       # which feature: another prompt's run tells
    with pytest.raises(TypeError, match=r"\*="):
        x[..., 5].clamp_(0, 1)                                         # there are no numbers to read
    with pytest.raises(witt.CompileError, match="will produce"):
        x[..., 5].cpu()
    with pytest.raises(IndexError):
        x[..., fm.d_model]
    assert as_said(hf, ids, p.generate(6), slice(len(ids), None), slice(1, 3),
                   (..., "+=", v), ((..., 5), "*=", 2.0), ((..., [2, 5]), "=", 3.0), ((..., mask), "+=", 1.0),
                   ((..., 8), "=", 0.0), ((slice(None), 1, slice(None, None, 2)), "*=", 0.5), ((..., mask), "=", 0.25),
                   ((..., j), "+=", 1.5))


def test_an_assignment_needs_a_value_for_tokens_to_come(fm):
    """x = 0.5 * x over every token has no value for the ones that are not there
    yet: refused where it is written, and the message names the form that works."""
    p = fm.prompt(TEXT)
    with pytest.raises((TypeError, ValueError), match=r"\*="):
        p[witt.ALL][2].resid_post = p[witt.ALL][2].resid_post * 0.5
    with pytest.raises((TypeError, ValueError), match=r"\*="):
        p[witt.ALL][2].resid_post[..., 5] = p[witt.ALL][2].resid_post[..., 5] * 0.5
    assert p.version == 0


# ---------------------------------------------------------------------------
# Lines that must mean the same: attention heads, groups
# ---------------------------------------------------------------------------

def both(fm, one: str, other: str, later: bool = True) -> None:
    ids, w = fm.prompt(TEXT).token_ids, vector(fm, 1)
    out = []
    for lines in (one, other):
        p = fm.prompt(ids)
        z = p[:, fm.heads].attn_z
        exec(lines, {"z": z, "p": p, "torch": torch})
        if later:
            p[1][0].resid_post = w
        out.append((p[:][:].resid_post.cpu(), p[:, fm.heads].attn_z.cpu()))
    assert all(agree(a, b) for a, b in zip(*out)), (one, other)


@pytest.fixture()
def heads(fm):
    """The layers that have attention heads to edit, from the second one on."""
    layers = [l for l in range(1, fm.n_layers) if fm.spec.missing(l, "attn_z") is None]
    if fm.spec.n_heads < 4 or len(layers) < 2:
        pytest.skip("needs a model with four heads")
    fm.heads = layers
    yield layers
    del fm.heads


@pytest.mark.parametrize("one, other", [
    ("z[:, :, [0, 3]] = 0.0", "z[:, :, 0] = 0.0\nz[:, :, 3] = 0.0"),
    ("z[:, :, [0, 3]] *= 0.5", "z[:, :, 0] *= 0.5\nz[:, :, 3] *= 0.5"),
    ("z[:, :, [0, 3]] += 0.1", "z[:, :, 0] += 0.1\nz[:, :, 3] += 0.1"),
    ("z[:, :, [1, 2]] = 0.0", "z[:, :, 1:3] = 0.0"),
    ("z[:, :, torch.arange(z.shape[2]) != 1] = 0.0", "z[:, :, 0] = 0.0\nz[:, :, 2:] = 0.0"),
    ("z[2, :, [0, 3]] = 0.0", "z[2, :, 0] = 0.0\nz[2, :, 3] = 0.0"),
    ("z.movedim(2, 0)[[0, 3]] = 0.0", "z[:, :, 0] = 0.0\nz[:, :, 3] = 0.0"),
    ("for h in (3, 0): z[:, 1, h].zero_()", "z[:, 1, 0] = 0.0\nz[:, 1, 3] = 0.0"),
])
def test_a_list_of_heads_is_each_of_them(fm, heads, one, other):
    both(fm, one, other)


def test_a_group_is_each_of_its_prompts(fm):
    texts, w = [TEXT, "The Colosseum is in the city of the"], vector(fm, 1)
    ids = [fm.prompt(t).token_ids for t in texts]
    n = min(map(len, ids))
    ids = [i[:n] for i in ids]
    rows = torch.stack([vector(fm, 2), vector(fm, 3)])
    g, alone = fm.prompts(ids), [fm.prompt(i) for i in ids]
    x = g[:][-1][1:3].resid_post                                       # (prompt, layer, features)
    x[..., [2, 5]] = 0.0
    x[..., 7] += 1.0
    x *= rows[:, None]
    x[1, 0] = x[1, 0] + 1.0
    for i, p in enumerate(alone):
        y = p[-1][1:3].resid_post
        y[..., [2, 5]] = 0.0
        y[..., 7] += 1.0
        y *= rows[i]
        if i == 1:
            y[0] = y[0] + 1.0
    for p in (*g.prompts, *alone):
        p[1][0].resid_post = w
    for a, b in zip(g.prompts, alone):
        assert agree(a[:][:].resid_post.cpu(), b[:][:].resid_post.cpu())


def test_a_group_of_prompts_of_different_lengths(fm):
    """It cannot be stacked, so not read; each of its prompts is edited."""
    ids = [fm.prompt(t).token_ids for t in (TEXT, "The Colosseum is in")]
    g = fm.prompts(ids)

    def lines(x):
        x[..., 5] = 1.0
        x[..., 7] += 1.0
        x[..., [2, 5]] *= 0.5
        x[..., 0, 3].zero_()                                           # layer 1
        x[..., :4] = 0.25
    lines(g[:][:][1:3].resid_post)
    for a, i in zip(g.prompts, ids):
        p = fm.prompt(i)
        lines(p[:][1:3].resid_post)
        assert a.version == p.version == 5 and agree(a[:][:].resid_post.cpu(), p[:][:].resid_post.cpu())


def test_experts_are_banned_by_minus_infinity(fm):
    """router_logits[..., experts] = -inf, and again with one expert in common: as each expert alone."""
    layer = next((l for l in range(fm.n_layers) if fm.spec.missing(l, "router_logits") is None), None)
    if layer is None or fm.spec.n_experts < 4:
        pytest.skip("needs a mixture of experts")
    ban, ids = -float("inf"), fm.prompt(TEXT).token_ids
    p, q = fm.prompt(ids), fm.prompt(ids)
    x, y = p[:, layer].router_logits, q[:, layer].router_logits
    x[..., [0, 2]] = ban
    x[..., [1, 2]] = ban
    x += 1.0
    for e in (0, 2, 1):
        y[..., e] = ban
    y += 1.0
    a, b = witt.compute(x, y)
    assert a[:, :3].isneginf().all() and b[:, :3].isneginf().all() and agree(a[:, 3:], b[:, 3:])
    assert agree(p[-1].logits.cpu(), q[-1].logits.cpu()) and p[-1].logits.cpu().isfinite().all()
