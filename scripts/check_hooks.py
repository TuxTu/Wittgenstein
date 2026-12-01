"""Check that every engine internal witt hooks into exists in the installed
engine (WITT_SERVING=sglang|vllm). Needs no GPU.

    witt_python scripts/check_hooks.py

Run it after every engine upgrade. SGLang's HookRegistry logs a target it cannot
patch and carries on; vLLM's internals are wrapped by name. (At runtime the same
fault fails the affected requests; this finds it before any request is sent.)
"""
import dataclasses
import inspect
import os
import pkgutil
import sys


def check_sglang() -> int:
    from witt.backends.sglang.plugin import HOOKS
    before = {}
    for target in HOOKS:
        try:
            before[target] = pkgutil.resolve_name(target)
        except Exception as e:  # noqa: BLE001 — a renamed or removed target
            before[target] = e
    from sglang.srt.plugins import load_plugins
    load_plugins()  # runs every installed plugin's register(), then applies the hooks
    bad = 0
    for target, original in before.items():
        if isinstance(original, Exception):
            status = f"MISSING ({type(original).__name__}: {original})"
        elif pkgutil.resolve_name(target) is original:
            status = "NOT PATCHED"
        else:
            status = "patched"
        bad += status != "patched"
        print(f"  {status:11s}  {target}")
    print(f"{len(HOOKS) - bad}/{len(HOOKS)} witt hooks active")
    return 1 if bad else 0


def check_vllm() -> int:
    """What vllm/plugin.py wraps and reads, and how the wrapped code calls it."""
    import importlib
    from witt.backends.vllm.plugin import RUNNER_MODULE, WRAPPED
    mr = importlib.import_module(RUNNER_MODULE)
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch
    import vllm.ir as ir
    from vllm.model_executor.custom_op import CustomOp

    checks = []
    for name in WRAPPED:
        checks.append((f"{RUNNER_MODULE}.{name}", lambda n=name: pkgutil.resolve_name(f"{RUNNER_MODULE}:{n}")))
    source = inspect.getsource(mr.GPUModelRunner.execute_model)
    for call in ("self.prepare_inputs(", "need_eager=", "skip_compiled=", "self.model(**model_inputs)"):
        checks.append((f"execute_model calls {call}", lambda c=call: c in source or None))
    for cls, fields in ((InputBatch, ("req_ids", "num_reqs", "query_start_loc_np",
                                      "num_computed_tokens_np", "num_scheduled_tokens")),
                        (SchedulerOutput, ("scheduled_new_reqs", "finished_req_ids",
                                           "num_scheduled_tokens")),
                        (NewRequestData, ("req_id", "sampling_params"))):
        names = {f.name for f in dataclasses.fields(cls)}
        for f in fields:
            checks.append((f"{cls.__name__}.{f}", lambda f=f, names=names: f in names or None))
    # EagerKernels: custom ops' bound implementation, IR ops' scoped priority.
    checks.append(("CustomOp._forward_method, forward_cuda",
                   lambda: ("self._forward_method" in inspect.getsource(CustomOp.forward)
                            and hasattr(CustomOp, "forward_cuda")) or None))
    checks.append(("vllm.ir IrOp.set_priority, get_priority, impls",
                   lambda: all(hasattr(ir.op.IrOp, a) for a in ("set_priority", "get_priority"))
                   and "self.impls" in inspect.getsource(ir.op.IrOp.__init__) or None))
    bad = 0
    for label, probe in checks:
        try:
            ok = probe() is not None
            status = "ok" if ok else "MISSING"
        except Exception as e:  # noqa: BLE001
            status = f"MISSING ({type(e).__name__}: {e})"
        bad += status != "ok"
        print(f"  {status:8s}  {label}")
    print(f"{len(checks) - bad}/{len(checks)} vLLM internals as witt expects them")
    return 1 if bad else 0


if __name__ == "__main__":
    serving = os.environ.get("WITT_SERVING", "sglang")
    sys.exit(check_vllm() if serving == "vllm" else check_sglang())
