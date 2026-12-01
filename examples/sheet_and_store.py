"""What witt keeps, and what an edit costs: a walk through the sheet and the store.

    witt_python examples/sheet_and_store.py [MODEL] [--engine torch] [--device cpu]

Each line is one step: what was asked, whether the model ran, which tokens a
run returned, and how many vectors are kept. The rules it shows
(docs/guide.md "What is kept", docs/frontend-design-record.md §5a):

* a read keeps exactly the entries it refers to, and computes only the blank ones;
* an edit blanks only its rectangle (tokens at and after its first token, at
  its layer and above); a reference made before it shows what it showed;
* a clone starts with what its parent has kept (the same vectors, an index of
  its own); the same text made into a prompt again is another prompt;
* the edits of a prompt are records, kept as written (``p.edits``); a run
  applies a collapsed form of them, and what an assignment decides needs no run.
"""
import argparse

import torch

import witt

TEXT = "The Eiffel Tower is in the city of"


def run(m, text: str = TEXT, show=print):
    store, d = m.executor.store, m.d_model
    L = m.n_layers // 2                                  # the layer the walk edits
    size = d * torch.empty(0, dtype=m.dtype).element_size()
    start, log = store.nbytes, []

    def step(what: str, value=None):
        """Look at ``value`` (if any) and report what it took."""
        if value is not None:
            value.cpu()
        ran = value is not None and bool(m.last.executed)
        asked = sorted({str(pos) for key in (m.last.executed if ran else [])
                        for pos in m.last.plan.states[key].fetch.values()})
        kept = (store.nbytes - start) // size
        log.append((what, ran, asked, kept))
        show(f"{what:54} {'ran' if ran else '-':4} {', '.join(asked) or '-':16} {kept:5d} vectors kept")

    show(f"{'step':54} {'run':4} {'tokens returned':16}")
    p = m.prompt(text)
    step(f"p[:3][{L}].resid_post", p[:3][L].resid_post)
    step(f"p[2:4][{L}].resid_post       (token 2 is kept)", p[2:4][L].resid_post)
    step(f"p[:4][{L}].resid_post        (all of it is kept)", p[:4][L].resid_post)
    step(f"p[:][{L - 1}].resid_post", p[:][L - 1].resid_post)
    before = p[-1][L + 1].resid_post                     # a reference, made before the edit
    step(f"p[-1][{L + 1}].resid_post", before)
    was = before.cpu()

    p[3][L].resid_post += torch.ones(d)
    step(f"edit 1: p[3][{L}].resid_post += v")
    step(f"p[:][{L - 1}].resid_post      (below the edit)", p[:][L - 1].resid_post)
    step(f"p[:3][{L}].resid_post        (before its first token)", p[:3][L].resid_post)
    step(f"p[:][{L}].resid_post         (reaches into the rectangle)", p[:][L].resid_post)
    step("the reference made before the edit", before)
    assert torch.equal(before.cpu(), was)                # it shows what it showed

    q = p.clone()
    step(f"q = p.clone(); q[:][{L}].resid_post", q[:][L].resid_post)
    twin = m.prompt(text)
    step(f"the same text again: twin[:3][{L}].resid_post (its own)", twin[:3][L].resid_post)

    for _ in range(50):                                  # a long trace on one unit
        q[-1][L].resid_post += 0.01 * torch.ones(d)
    step(f"50 x  q[-1][{L}].resid_post += w; q[-1][-1].resid_post", q[-1][-1].resid_post)
    show(f"  q has {len(q.edits)} edits on record (sent to the model as one step); p still has {len(p.edits)}")

    q[:][L].resid_post = torch.zeros(d)                  # an assignment decides what is there
    step(f"q[:][{L}].resid_post = 0; q[:][{L}].resid_post", q[:][L].resid_post)
    show(f"  the trace of q[3][{L}].resid_post: {len(q[3][L].resid_post.edits)} edits, "
         f"the last {q[3][L].resid_post.edits[-1]}")
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--engine", default="torch")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    model = witt.load(args.model, engine=args.engine, device=args.device)
    run(model)
