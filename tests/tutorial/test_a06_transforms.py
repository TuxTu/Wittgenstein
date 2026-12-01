"""A06 (tutorial/06-transforms.md), rebuild checks: each reduction against its formula."""
import pytest
import torch

from witt import transforms
from witt.sae import activations
from witt.transforms import Transform

N, D = 4, 10


def _close(a, b):
    return torch.allclose(a.float(), b.float(), atol=1e-5, rtol=1e-5, equal_nan=True)


@pytest.fixture
def x():
    return torch.randn(N, D, generator=torch.Generator().manual_seed(0))


def test_project_gather_logprob(x):
    B = torch.randn(3, D)
    assert _close(transforms.apply(Transform.project(B), x), x @ B.T)
    assert _close(transforms.apply(Transform.gather([3, 1]), x), x[:, [3, 1]])
    assert _close(transforms.apply(Transform.logprob([2, 7]), x), torch.log_softmax(x, -1)[:, [2, 7]])


def test_next_logprob_scores_the_following_token(x):
    nxt = torch.tensor([1, -1, 3, 0])
    out = transforms.apply(Transform.next_logprob(), x, next_ids=nxt)
    lp = torch.log_softmax(x, -1)
    assert out.shape == (N, 1)
    assert _close(out[[0, 2, 3], 0], lp[[0, 2, 3], [1, 3, 0]])
    assert torch.isnan(out[1, 0])                            # no next token was computed


def test_topk_packs_values_then_indices(x):
    out = transforms.apply(Transform.topk(3), x)
    v, i = x.topk(3, dim=1)
    assert out.shape == (N, 6) and _close(out[:, :3], v) and torch.equal(out[:, 3:].long(), i)


def test_features_are_the_sae_encoding(x):
    enc = torch.randn(5, D + 2)
    assert _close(transforms.apply(Transform.features(enc), x), activations(x, enc))


def test_lens_maps_rows_to_logits_then_reduces(x, monkeypatch):
    W = torch.randn(7, D)
    lens = lambda rows, translator: rows @ W.T                       # noqa: E731
    t = Transform.lens(then=Transform.topk(2))
    want = transforms.apply(Transform.topk(2), x @ W.T)
    assert _close(transforms.apply(t, x, lens=lens), want)
    sizes = []
    counted = lambda rows, translator: sizes.append(len(rows)) or lens(rows, translator)   # noqa: E731
    monkeypatch.setattr(transforms, "LENS_CHUNK", 3)                 # rows in chunks: same result
    assert _close(transforms.apply(t, x, lens=counted), want)
    assert max(sizes) <= 3 and sum(sizes) == len(x) and len(sizes) == -(-len(x) // 3)   # really chunked
    assert _close(transforms.apply(Transform.lens(), x, lens=lens), x @ W.T)


def test_width_of_each_kind():
    assert Transform.project(torch.randn(3, D)).width(D) == 3
    assert Transform.gather([1, 2]).width(D) == 2
    assert Transform.logprob([5]).width(D) == 1
    assert Transform.next_logprob().width(D) == 1
    assert Transform.topk(4).width(D) == 8
    assert Transform.features(torch.randn(6, D + 2)).width(D) == 6
    assert Transform.lens().width(D, vocab=50) == 50
    assert Transform.lens(then=Transform.topk(3)).width(D, vocab=50) == 6


@pytest.mark.parametrize("t,why", [
    (Transform.project(torch.randn(3, D + 1)), "basis"),
    (Transform.features(torch.randn(3, D)), "SAE encoder"),
    (Transform.topk(0), "topk"),
    (Transform.topk(D + 1), "topk"),
    (Transform.gather([D]), "out of range"),
    (Transform.logprob([-1]), "out of range"),
    (Transform("nonsense"), "unknown"),
    (Transform("topk", size=2, then=Transform.topk(1)), "only a lens"),
    (Transform.lens(torch.randn(D, D)), "translator"),
])
def test_check_says_why(t, why):
    assert why in t.check(D, vocab=50)


def test_check_accepts_what_fits():
    for t in (Transform.project(torch.randn(3, D)), Transform.topk(D), Transform.gather([0, D - 1]),
              Transform.lens(torch.randn(D + 1, D), then=Transform.logprob([49])), Transform.next_logprob()):
        assert t.check(D, vocab=50) is None
    assert "vocabulary" in Transform.lens().check(D, vocab=0)
