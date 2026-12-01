"""Merge a PEFT LoRA adapter into its base model's weights, so a serving engine
can load the result as an ordinary checkpoint (W' = W + s·B·A, s = α/r, or
α/√r with rsLoRA).

    witt_python scripts/merge_lora.py BASE ADAPTER OUT

BASE and ADAPTER are local paths or HF repo ids (resolved through the HF cache).
"""
import json
import os
import shutil
import sys

from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file


def local(path: str) -> str:
    return path if os.path.isdir(path) else snapshot_download(path)


def main(base: str, adapter: str, out: str) -> None:
    base, adapter = local(base), local(adapter)
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / (r ** 0.5 if cfg.get("use_rslora") else r)
    lora = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    os.makedirs(out, exist_ok=True)
    merged = 0
    for name in sorted(os.listdir(base)):
        src = os.path.join(base, name)
        if name.endswith(".safetensors"):
            w = load_file(src)
            for key in list(w):
                stem = key[:-len(".weight")] if key.endswith(".weight") else None
                a = stem and lora.get(f"base_model.model.{stem}.lora_A.weight")
                if a is not None:
                    b = lora[f"base_model.model.{stem}.lora_B.weight"]
                    w[key] = (w[key].float() + scale * (b.float() @ a.float())).to(w[key].dtype)
                    merged += 1
            save_file(w, os.path.join(out, name), metadata={"format": "pt"})
        elif os.path.isfile(src):
            shutil.copy(src, os.path.join(out, name))
    want = sum(k.endswith("lora_A.weight") for k in lora)
    if merged != want:
        raise SystemExit(f"merged {merged} of the adapter's {want} matrices: key names differ")
    print(f"merged {merged} matrices (scale {scale:.3f}) into {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
