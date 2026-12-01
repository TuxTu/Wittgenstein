"""Planted bugs for A09 (tutorial/09-oracle.md, part 2), one per WITT_MUTANT name.

A pytest plugin (``-p tests.tutorial.mutants``, as tutorial/assign.py loads it):
before any backend exists it swaps one piece of the torch backend's own code
for a wrong version. Each is a mistake that comparing the torch backend with
the reference oracle catches, and that checking ``witt.edits`` cannot: the
definitions every backend shares stay correct.

    padding           prefill rows of a left-padded request ignore its padding
    resid_mid         an edit of the stream inside a layer edits only the
                      attention output joining it
    read_before_edit  at an inner site (attn_z, mlp_act, ...), reads see the
                      value before the site's edits
"""
import os

from witt.backends.torch import TorchBackend
from witt.backends.torch import forward as fwd
from witt.core import arch


def _padding():
    plan = fwd.plan

    def wrong(windows, reqs, pads, prefill, *args, **kw):
        if prefill:
            windows = [(r0 - pads[b], p0, n) if n else (r0, p0, n) for b, (r0, p0, n) in enumerate(windows)]
        return plan(windows, reqs, pads, prefill, *args, **kw)
    fwd.plan = wrong


def _resid_mid():
    def _component(self, i, module, stream):
        comp, stream_site = (i, module), (None if stream is None else (i, stream))

        def hook(m, args, output):
            f = self._fwd
            if f is None or not (f.busy(comp) or (stream_site and f.busy(stream_site))):
                return None
            c = output[0] if isinstance(output, tuple) else output
            c = f.observe(comp, f.apply(comp, c))
            if stream_site is not None and f.busy(stream_site):
                r = f.layer_input[i].to(c.device)
                if stream_site in f.edits:
                    c = f.apply(stream_site, c)                  # the bug: c alone, not r + c
                c = f.observe(stream_site, c, residual=r)
            return (c,) + tuple(output[1:]) if isinstance(output, tuple) else c
        return hook
    TorchBackend._component = _component


def _read_before_edit():
    inner = TorchBackend._inner

    def _inner(self, site, anchor, m):
        if anchor.kind != "in":
            return inner(self, site, anchor, m)
        index = arch.input_index(m, anchor.arg)

        def pre(module, args, kwargs):
            f = self._fwd
            if f is None or not f.busy(site):
                return None
            x = arch.pick_input(args, kwargs, anchor.arg, index)
            f.observe(site, x)                                   # the bug: read, then edit
            x = f.apply(site, x)
            if anchor.arg and anchor.arg in kwargs:
                return args, {**kwargs, anchor.arg: x}
            return tuple(args[:index]) + (x,) + tuple(args[index + 1:]), kwargs
        return [m.register_forward_pre_hook(pre, with_kwargs=True)]
    TorchBackend._inner = _inner


MUTANTS = {"padding": _padding, "resid_mid": _resid_mid, "read_before_edit": _read_before_edit}


def pytest_configure(config):
    name = os.environ.get("WITT_MUTANT")
    if name:
        MUTANTS[name]()
