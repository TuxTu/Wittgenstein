#!/bin/bash
# Run the test suite (as test.sbatch) for several models in one allocation:
#   WITT_MODELS="models/tiny/qwen3 models/tiny/gpt2" sbatch -q devel --gpus=1 scripts/test_matrix.sbatch
# Per-model engine args come from scripts/test_families.sh's table when the model
# is a tiny family checkpoint. Prefix WITT_SRC=$(scripts/snapshot.sh) to run the
# committed code.
#SBATCH -A berzelius-2026-167
#SBATCH -t 01:00:00
#SBATCH -J witt-matrix
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
nvidia-smi -L
status=0
for model in $WITT_MODELS; do
    args='{}'
    [ "$(basename "$model")" = olmo2 ] && [ "${WITT_SERVING:-sglang}" = sglang ] && args='{"attention_backend": "triton"}'
    echo "######## $model"
    WITT_TEST_MODEL="$model" WITT_ENGINE_ARGS="$args" bash scripts/test.sbatch || status=1
done
exit $status
