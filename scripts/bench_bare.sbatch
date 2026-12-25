#!/bin/bash
# witt against the bare engine, on one GPU:
#   WITT_SERVING=sglang sbatch -A <account> -p <partition> --gpus=1 -c 8 scripts/bench_bare.sbatch MODEL [options]
#SBATCH -t 00:20:00
#SBATCH -J witt-bench-bare
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
nvidia-smi --query-gpu=name --format=csv,noheader
for who in "$WITT_SERVING" "witt-$WITT_SERVING"; do
    witt_python "$WITT_CODE/scripts/bench_bare.py" "$who" "$@" 2>&1 | grep -E "^ROW|^###|Error|Traceback|assert" | cut -c1-220
done
