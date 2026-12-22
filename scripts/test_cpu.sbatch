#!/bin/bash
# One family's CPU suite: the task of the array scripts/cpu_families.sh submits.
#SBATCH -t 00:20:00
#SBATCH -J witt-cpu
#SBATCH -o logs/%x-%A-%a.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/env.sh
families=($WITT_FAMILIES)
f=${families[${SLURM_ARRAY_TASK_ID:-0}]}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
WITT_TEST_MODEL="$WITT_ROOT/models/tiny/$f" witt_python -m pytest -q -p no:cacheprovider "$WITT_CODE/tests"
status=$?
echo "$f: exit $status ($(basename "$WITT_CODE"))"
exit $status
