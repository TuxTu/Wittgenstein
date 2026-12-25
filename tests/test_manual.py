"""docs/manual.md and docs/first-steps.md: the examples print what the pages show,
and the manual names everything there is.

The pages name a real model, so their examples run where that is in the cache,
once: in the CPU suite, on the family that model is of. The rest needs no model.
"""
import inspect
import os
import re
import sys

import pytest
import torch

import witt
from conftest import MODEL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import manual                                            # noqa: E402  (scripts/manual.py)

NAMED = "Qwen/Qwen3-0.6B"
FIRST = os.path.join(ROOT, "docs", "first-steps.md")
pages = pytest.mark.parametrize("path", [manual.PAGE, FIRST], ids=os.path.basename)


def _page(path: str = manual.PAGE) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _in_the_cache(name: str) -> bool:
    from huggingface_hub import try_to_load_from_cache
    return all(isinstance(try_to_load_from_cache(name, f), str)
               for f in ("config.json", "model.safetensors", "tokenizer.json"))


@pytest.mark.skipif(MODEL != NAMED and not MODEL.rstrip("/").endswith("/qwen3"), reason="another family")
@pytest.mark.skipif(torch.cuda.is_available(), reason="its numbers are those of a CPU")
@pytest.mark.skipif(not _in_the_cache(NAMED), reason=f"{NAMED} is not in the cache")
@pages
def test_the_examples_print_what_the_page_shows(path):
    found = []
    _, ran, differ = manual.run(_page(path), report=found.append, device="cpu")
    assert ran > (50 if path == manual.PAGE else 15) and not differ, "\n".join(found)


@pages
def test_running_the_page_changes_only_what_its_examples_print(path):
    page = _page(path)
    parts = manual.parse(page)
    assert "\n".join(line for part in parts for line in part.render()) == page
    assert [part.kind for part in parts].count("session") == (path == manual.PAGE)


def test_the_page_names_everything():
    page = _page()
    missing = [n for n in witt.__all__ if not re.search(rf"\b{n}\b", page)]
    missing += [n for n in witt.MODULES if f"`{n}`" not in page]
    missing += [n for n in inspect.signature(witt.load).parameters if n != "path" and not re.search(rf"`{n}[`=]", page)]
    for cls in (witt.Model, witt.Prompt, witt.Generation, witt.Chat, witt.Monitor, witt.Event):
        own = [n for n, f in vars(cls).items() if not n.startswith("_") and (callable(f) or isinstance(f, property))]
        missing += [f"{cls.__name__}.{n}" for n in own if not re.search(rf"\b{n}\b", page)]
    missing += [n for n in inspect.signature(witt.Prompt.generate).parameters
                if n not in ("self", "max_new_tokens") and not re.search(rf"\b{n}\b", page)]
    assert not missing


@pages
def test_the_links_of_the_page_lead_somewhere(path):
    for target in re.findall(r"\]\(([^)]+)\)", _page(path)):
        to, _, place = target.partition("#")
        if to.startswith("http"):
            continue
        at = os.path.join(ROOT, "docs", to) if to else path
        assert os.path.exists(at), target
        if place:
            with open(at, encoding="utf-8") as f:
                heads = re.findall(r"^#+ (.+)$", f.read(), flags=re.M)
            assert place in {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in heads}, target


EXAMPLE = """Text stays.

```python
x = 1.50
print("said"); x * 2
```
```
said
2.999
```

```python
y = x
```

```python
1 / 0
```

<!-- not run -->
```python
raise SystemExit
```
"""


def test_an_example_shows_what_it_printed_and_the_value_of_its_last_line():
    reports = []
    new, ran, differ = manual.run(EXAMPLE, report=reports.append)
    assert (ran, differ) == (3, 1) and "ZeroDivisionError" in reports[0]          # 2.999: rounding
    assert "```\nsaid\n3.0\n```" in new and "```\nZeroDivisionError: division by zero\n```" in new
    assert "y = x\n```\n\n```python" in new                                       # it printed nothing
    assert manual.run(new, report=reports.append)[2] == 0


@pytest.mark.parametrize("shown, got, same", [
    (["tensor(1.2345)"], ["tensor(1.2350)"], True), (["tensor(1.2345)"], ["tensor(1.25)"], False),
    (["28 layers"], ["29 layers"], False), (["a  b"], ["a b"], True), (None, None, True), (None, ["x"], False),
    (["p0[3] @v0 of p1#g2"], ["p385[3] @v0 of p386#g4"], True), (["p0[3] @v0"], ["p385[4] @v0"], False)])
def test_numbers_may_differ_by_rounding_and_words_may_not(shown, got, same):
    assert manual.agree(shown, got, 3e-3) is same
