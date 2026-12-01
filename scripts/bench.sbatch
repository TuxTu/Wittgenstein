#!/bin/bash
# The workload benchmarks on a serving engine (WITT_SERVING) and the torch
# engine (scripts/bench_workloads.py):
#   WITT_SRC=$(scripts/snapshot.sh) sbatch -q devel --gpus=1 scripts/bench.sbatch [model]
#SBATCH -A berzelius-2026-167
#SBATCH -t 01:00:00
#SBATCH -J witt-bench
#SBATCH -o logs/%x-%j.out
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/env.sh
nvidia-smi -L
model=${1:-Qwen/Qwen3-0.6B}
run() {
    witt_python "$WITT_CODE/scripts/bench_workloads.py" "$model" "$@" 2>&1 |
        grep -v "Warning\|warnings.warn\|it/s\]\|resource_tracker\|KeyError\|Traceback\|cache\[rtype\]"
}
witt_python -c "import witt; print('witt from', witt.__file__)"
echo "##### engine overhead (plain vs instrumented requests)"
witt_python "$WITT_CODE/scripts/bench_engine.py" "$model" 2>&1 | grep -E "requests x"
echo "##### engine=$WITT_SERVING"; run --engine "$WITT_SERVING"
if [ "$WITT_SERVING" = sglang ]; then
    echo "##### engine=sglang, resid_post graph-resident"
    run --engine sglang --graph-sites '{"resid_post": "all"}' --only steer_decode rl_step
fi
echo "##### engine=torch"; run --engine torch
