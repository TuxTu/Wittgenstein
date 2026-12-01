"""Does a model load and run under the plugin? Prints one line per call.

    witt_python scripts/probe_models.py MODEL [DTYPE] [ENGINE_ARGS_JSON]

Checks, in order: SGLang loads and decodes the model; an instrumented request
runs (a set on the residual stream reads back exactly); greedy tokens agree
with the fp32 HF model.
"""
import json
import sys
import time
import traceback

import torch


def main(model: str, dtype: str = "bfloat16", extra: str = "{}") -> None:
    from transformers import AutoTokenizer

    from witt.backends.base import BackendRequest
    from witt.backends.reference import ReferenceBackend
    from witt.backends.sglang import SGLangBackend
    from witt.wire import Positions, WireOp, WireProgram, WireRead

    tag = f"{model.rstrip('/').split('/')[-1]:12s} {dtype:9s} {extra:40s}"
    tok = AutoTokenizer.from_pretrained(model)
    ids = tok("The capital of Australia is Canberra, and the capital of", add_special_tokens=False)["input_ids"]
    status = {}
    t0 = time.perf_counter()
    try:
        args = dict(dtype=dtype, mem_fraction_static=0.5, log_level="error")
        args.update(json.loads(extra))
        with SGLangBackend(model, **args) as b:
            status["load_s"] = round(time.perf_counter() - t0)
            clean = b.execute([BackendRequest(ids, WireProgram(), max_new_tokens=8)])[0]
            status["clean"] = "ok"
            spec, mid = b.spec, b.spec.n_layers // 2
            target = torch.randn(spec.hidden_size).to(getattr(torch, dtype)).float()
            prog = WireProgram(ops=[WireOp(mid, "resid_post", Positions.list([3]), "set", value=target)],
                               reads=[WireRead("r", mid, "resid_post", Positions.range(0, None))])
            try:
                res = b.execute([BackendRequest(ids, prog, max_new_tokens=4)])[0]
                status["witt"] = "exact" if torch.equal(res.result["r"][3].float(), target) else "INEXACT"
            except Exception as e:  # noqa: BLE001
                status["witt"] = f"FAIL {str(e)[:150]}"
        hf = ReferenceBackend(model, dtype=torch.float32)
        ref = hf.execute([BackendRequest(ids, WireProgram(), max_new_tokens=8)])[0]
        hf.close()
        agree = sum(a == r for a, r in zip(clean.output_ids, ref.output_ids))
        status["tokens_vs_hf32"] = f"{agree}/8"
    except Exception as e:  # noqa: BLE001
        status["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        traceback.print_exc()
    print(f"PROBE {tag} {json.dumps(status)}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
