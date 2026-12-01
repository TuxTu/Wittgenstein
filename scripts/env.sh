# Shared settings for running witt-engine inside a serving engine's official
# container. Source this; it defines paths and the `witt_python` function.
# WITT_SERVING picks the engine: sglang (default) or vllm.
#
# SGLang >= 0.5.12 ships only glibc-2.34 wheels and Berzelius runs RHEL 8
# (glibc 2.28), so the newest engines run from their official images under
# Apptainer. witt-engine is installed into a thin overlay venv chained to the
# image's environment (scripts/setup.sh), which is what makes its
# `sglang.srt.plugins` entry point visible to SGLang (vLLM needs none: the
# backend names its worker extension when it starts the engine).

WITT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WITT_ROOT
export WITT_SERVING="${WITT_SERVING:-sglang}"
case "$WITT_SERVING" in
    sglang) _IMAGE=sglang-v0.5.22 ;;
    vllm)   _IMAGE=vllm-v0.32.0 ;;
    *) echo "WITT_SERVING=$WITT_SERVING: sglang or vllm" >&2; return 1 ;;
esac
export WITT_SIF="${WITT_SIF:-$WITT_ROOT/containers/$_IMAGE.sif}"
export WITT_VENV="${WITT_VENV:-$WITT_ROOT/.venv-$WITT_SERVING}"

# Keep every cache in project space: home has a 20 GiB quota. WITT_CACHE: where
# (default: your own directory in the project space this tree lives in).
_PROJ="$(echo "$WITT_ROOT" | sed -n 's|^\(/proj/[^/]*\)/.*|\1|p')"
_CACHE="${WITT_CACHE:-${_PROJ:-$HOME}${_PROJ:+/users/$USER}/.cache}"
export HF_HOME="${HF_HOME:-$_CACHE/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$_CACHE}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$_CACHE/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$_CACHE/torchinductor}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$_CACHE}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"   # compute nodes may lack internet

# The code a job runs: a snapshot (scripts/snapshot.sh) when WITT_SRC is set,
# else the live tree. PYTHONPATH wins over the editable install; PYTHONSAFEPATH
# keeps the working directory (the live tree's root) off sys.path.
if [ -n "${WITT_SRC:-}" ]; then
    export PYTHONPATH="$WITT_SRC${PYTHONPATH:+:$PYTHONPATH}" PYTHONSAFEPATH=1
fi
export WITT_CODE="${WITT_SRC:-$WITT_ROOT}"

# On a MIG slice CUDA_VISIBLE_DEVICES holds a MIG UUID, which SGLang's automatic
# NUMA lookup cannot map to an NVML index. NUMA pinning is a performance nicety,
# so skip it there; full GPUs keep it.
case "${CUDA_VISIBLE_DEVICES:-}" in *MIG-*) export SGLANG_AUTO_NUMA_BIND=0 ;; esac

witt_python() {
    apptainer exec --nv --bind /proj "$WITT_SIF" "$WITT_VENV/bin/python" "$@"
}
