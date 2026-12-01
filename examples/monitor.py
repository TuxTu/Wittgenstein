"""Watch a generation while it runs (witt.monitor).

Two kinds of event, reported as the engine computes each position:

* a value event: the middle layer's logit lens already names the token the
  model is about to write (its final top-1): that choice was settled by half
  depth;
* a token event: the generated text completes a given word.

    witt_python examples/monitor.py [--model Qwen/Qwen3-4B] [--engine sglang] [--word Paris]
"""
import argparse
import time

import witt


def run(m, question: str, word: str, new: int = 128, show=print):
    tok = m.tokenizer
    p = (m.chat([{"role": "user", "content": question}], enable_thinking=False)
         if tok.chat_template else m.prompt(question))
    g = p.generate(new)
    half = m.spec.n_layers // 2
    mid, final = g[:][half].resid_post.lens().topk(1), g[:][-1].logits.topk(1)

    def settled(ev):
        return int(ev["mid"][1][0]) == int(ev["final"][1][0])

    t0, events = time.perf_counter(), []
    for ev in witt.monitor(g, when=[settled, word], mid=mid, final=final):
        events.append(ev)
        if settled(ev):
            what = f"next {tok.decode([int(ev['final'][1][0])])!r} settled by layer {half}"
        else:
            what = f"{word!r} completed: {tok.decode(ev.token_ids[-6:])!r}"
        show(f"{ev.time * 1e3:8.1f} ms  step {ev.step:3d}  at {ev.piece!r:14} {what}")
    wall = time.perf_counter() - t0
    n = sum(map(settled, events))
    show(f"{n} of {new - 1} positions settled by half depth; the run took {wall * 1e3:.0f} ms"
         + (f", the first event came at {events[0].time * 1e3:.0f} ms" if events else ""))
    show(f"text: {g.text!r}")
    return events


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--engine", default="sglang")
    ap.add_argument("--word", default="Paris")
    ap.add_argument("--question", default="Name three famous landmarks of France and say where each is.")
    args = ap.parse_args()
    m = witt.load(args.model, engine=args.engine)
    run(m, args.question, args.word)
    m.engine.close()
