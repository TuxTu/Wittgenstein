# A12 · Live monitoring

**Time** 3 h · **Track** CPU (GPU optional) · **Parts** read, rebuild 2 functions, extend: regex triggers

**Begin** with `python3 tutorial/assign.py start A12`, from `engine-neutral`. It blanks the functions you will rebuild, so the reading below shows you their contracts (signatures and docstrings) and not their answers.

## Goal

`witt.compute` returns values after the run. `witt.monitor` reports a
generation's hidden states position by position *while the engine generates*.
This feature cuts across every layer: a front-end object, a flag on wire
reads, a callback through the executor and the backend protocol, and a
background data path out of the engine. It shows how a vertical feature is
added without breaking the layering, and how it was made cheap: 1.5-3.6% of
decode throughput.

## Read

1. `docs/guide.md`, "Monitoring while it runs"; `docs/compile-interface.md`
   semantics item 10 and the executor note in §5.
2. `witt/frontend/monitor.py`: the module docstring, `Event`, `_Read`,
   `_Member`, `Monitor` (`__iter__` and its thread, `run`, `_execute`,
   `_deliver`), `_trigger`.
3. Down the stack: `WireRead.live` and `wire.TOKENS`; `compile.lower(live=)`;
   `execute.LiveReads` and `_run_stage`; `backends/base.py` (`on_rows`);
   torch `_hand_over` and `Forward.collect`; reference `execute`; serving
   `begin_forward` (the token copy), `end_forward` / `_live_rows`, `LiveStream`,
   `store.put_events` / `take_events`, `client.LiveReader`.
4. `witt/frontend/model.py`: `DELIVERING` and the lock. Why can a callback not
   call `witt.compute`?
5. `docs/sglang-integration.md` §7, the monitoring performance table, and
   `scripts/bench_monitor.py`.

## Try it

```python
p = m.prompt("The Eiffel Tower is in the city of")
g = p.generate(12, temperature=1.0)
for ev in witt.monitor(g, when=lambda ev: ev.step % 3 == 0, h=g[:][2].resid_post.norm(dim=-1),
                       top=g[:].logits.topk(1)[1]):
    print(ev.step, repr(ev.piece), float(ev["h"]), ev["top"].tolist(), f"{ev.time*1e3:.1f} ms")
```

## Questions

1. An event at step k carries the token *fed in* at position P + k. Which
   token is that, and why does the last generated token never get an event?
2. `_deliver` skips steps it has seen. Under what engine behaviour does a
   position arrive twice?
3. On SGLang, which thread runs `_deliver`, and which runs the model? What
   keeps a slow callback from slowing generation, and what happens to events
   when it is slow anyway?
4. `docs/sglang-integration.md` (the "Live reads" bullet of §3, and the notes
   under §7's monitoring table) describes how live rows leave the GPU: no
   index tensor goes to the device, and the store is written by a background
   thread. Say what each design avoids, in terms of what the GPU stream and the
   engine's Python thread would otherwise wait for. (A first version that did
   both made graph-resident decode almost twice as slow.)
5. A text trigger decodes a window of the last tokens, not all of them. Why is
   a window needed, why can't the text's own tokenization (`encode(text)`) size
   it, and how does `_trigger` size it instead?

## Part 1: rebuild

```bash
python3 tutorial/assign.py start A12
```

blanks `monitor._trigger` and `Monitor._deliver`. Notes:

* `_trigger(when, tokenizer)` returns a test of an event. It handles None,
  ids, strings, callables, and lists mixing them. Anything else is a `TypeError`.
  A string fires where an occurrence (overlaps count) ends past the text before
  this token. `tests/tutorial/test_a12_monitor.py` checks it against that
  definition, by brute force.
* `_deliver(key, rows)` runs on the backend's thread. It turns one forward's rows
  of one generation into events: tokens recorded, each step reported once,
  values evaluated at that one position, `previous` linked (reported or not),
  the trigger applied, and the callback called with `DELIVERING` set.

```bash
python3 tutorial/assign.py check A12
```

## Part 2: extend with regular expressions as triggers

Spec and acceptance tests: `tests/tutorial/test_a12_regex.py`. With a
compiled pattern you can stop on "any number", "a date" or "the answer
format", not only a fixed string. A pattern can match text of any length, so
the fixed window used for strings does not work. What does that cost per
event, and is it acceptable for a monitor (how long are generations, and how
fast are events)?

```bash
python3 tutorial/assign.py check A12 --all
```

## Going further

A monitor only reports. Sketch closed-loop control: on a trigger, stop the
generation, or switch an edit on for the rest of it. Which layers would have
to change? Where would the trigger be evaluated so that the decision is made
before the next forward, and not one or more steps late?
