"""A natural-language autoencoder's verbalizer, through witt: ASSERT-KTH/tiny-nla's
code decoder rewrites a Python function from ONE activation vector of Qwen3-8B.

1. Encode: Qwen3-8B's residual stream after layer 2L/3, at each function's last
   token (one batched read on the engine).
2. Verbalize: the vector, centred and scaled to norm 300, replaces the
   embedding of the injection token between "<concept>" and "</concept>" in
   the decoder's prompt (``inject`` at ``placeholders``); the decoder writes
   the function back, greedily, all inputs in one batch.
3. Score as the tiny-nla demo does: exact match, identifier recall, AST-skeleton
   similarity (about 0.52 for two unrelated functions).

    witt_python examples/nla.py [--engine sglang]
"""
import argparse
import ast
import difflib
import os
import re

import numpy as np
import torch
import yaml

import witt
from witt.frontend.group import PromptGroup
from witt.methods.verbalize import inject, placeholders

BASE, REPO, SUB = "Qwen/Qwen3-8B", "ASSERT-KTH/tiny-nla", "code-decoder"
FUNCTIONS = [
    "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a",
    "def is_palindrome(s):\n    t = ''.join(c.lower() for c in s if c.isalnum())\n    return t == t[::-1]",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
    "def flatten(xs):\n    out = []\n    for x in xs:\n        out.extend(flatten(x) if isinstance(x, list) else [x])\n    return out",
    "def count_words(text):\n    counts = {}\n    for w in text.split():\n        counts[w] = counts.get(w, 0) + 1\n    return counts",
    "def binary_search(xs, target):\n    lo, hi = 0, len(xs) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n"
    "        if xs[mid] == target:\n            return mid\n        if xs[mid] < target:\n            lo = mid + 1\n"
    "        else:\n            hi = mid - 1\n    return -1",
]
CODE = re.compile(r"<code>\s*(.*?)\s*</code>", re.DOTALL)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def decoder_dir() -> str:
    """The decoder's weights with Qwen3-8B's tokenizer files beside them (the
    checkpoint ships none), as one directory the engines can load. Only the
    tokenizer files are linked: a base weight index there would win."""
    from huggingface_hub import snapshot_download
    dec = os.path.join(snapshot_download(REPO, allow_patterns=[f"{SUB}/*"]), SUB)
    tok = snapshot_download(BASE, allow_patterns=list(TOKENIZER_FILES))
    cache = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    out = os.path.join(os.path.dirname(cache), "witt-models", "tiny-nla-code-decoder")
    os.makedirs(out, exist_ok=True)
    wanted = {name: os.path.join(dec, name) for name in os.listdir(dec)}
    wanted.update({name: os.path.join(tok, name) for name in TOKENIZER_FILES
                   if os.path.exists(os.path.join(tok, name)) and name not in wanted})
    for name in os.listdir(out):                       # whatever is not wanted goes
        if name not in wanted:
            os.remove(os.path.join(out, name))
    for name, src in wanted.items():
        link = os.path.join(out, name)
        if not os.path.lexists(link):
            os.symlink(os.path.realpath(src), link)
    return out


def idents(src: str):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set(re.findall(r"[A-Za-z_]\w*", src))
    return {v for n in ast.walk(tree) for a in ("id", "arg", "name", "attr")
            if isinstance(v := getattr(n, a, None), str)}


def skeleton(src: str):
    return [type(n).__name__ for n in ast.walk(ast.parse(src))]


def run(engine: str = "sglang", new: int = 256, show=print):
    srcs = [ast.unparse(ast.parse(f)) for f in FUNCTIONS]
    base = witt.load(BASE, engine=engine)
    layer = (2 * base.spec.n_layers) // 3
    h = witt.compute(*[base.prompt(s)[-1][layer].resid_post for s in srcs])
    vectors = torch.stack([v.float().cpu() for v in h])
    base.engine.close()

    path = decoder_dir()
    meta = yaml.safe_load(open(os.path.join(path, "nla_meta.yaml")))["tokens"]
    mu = torch.from_numpy(np.load(os.path.join(path, "centre_mean.npy")).reshape(-1)).float()
    av = witt.load(path, engine=engine)
    chats = [av.chat([{"role": "user", "content": f"<concept>{meta['injection_char']}</concept>"}])
             for _ in srcs]
    for c, v in zip(chats, vectors - mu):
        at = placeholders(c, meta["injection_token_id"], left=meta["injection_left_neighbor_id"],
                          right=meta["injection_right_neighbor_id"])
        inject(c, at, v[None], norm=300.0)               # the embedding of the injection token
    outs = PromptGroup(chats).generate(new).texts
    rows = []
    for src, out in zip(srcs, outs):
        m = CODE.search(out)
        pred = m.group(1) if m else out.strip()
        try:
            sim = difflib.SequenceMatcher(None, skeleton(pred), skeleton(src)).ratio()
        except SyntaxError:
            sim = float("nan")
        recall = len(idents(pred) & idents(src)) / max(len(idents(src)), 1)
        rows.append((pred.strip() == src.strip(), recall, sim))
        show(f"{src.splitlines()[0]:42s} exact {rows[-1][0]!s:5s} recall {recall:.2f}  AST {sim:.3f}")
    exact, recall, sim = (sum(r[i] for r in rows) / len(rows) for i in range(3))
    show(f"mean over {len(rows)}: exact {exact:.2f}, identifier recall {recall:.2f}, AST similarity {sim:.3f}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="sglang")
    run(ap.parse_args().engine)
