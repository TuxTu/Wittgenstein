#!/bin/bash
# Tensor parallelism: the plugin across two GPUs against single-GPU references.
#   WITT_SRC=$(scripts/snapshot.sh) sbatch --gpus=2 scripts/test_tp.sbatch
#SBATCH -A berzelius-2026-167
#SBATCH -t 00:50:00
#SBATCH -J witt-tp
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/env.sh
nvidia-smi -L
witt_python -c "import witt; print('witt from', witt.__file__)"
status=0
for model in ${WITT_MODELS:-models/tiny/qwen3 models/tiny/qwen3_moe models/tiny/gemma2 Qwen/Qwen3-0.6B}; do
    echo "######## $model"
    WITT_TEST_MODEL=$model witt_python -m pytest -q -rs "$WITT_CODE/tests/test_tp.py" || status=1
done
exit $status
