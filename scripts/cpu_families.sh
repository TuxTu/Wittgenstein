#!/bin/bash
# The CPU suites on every tiny family, side by side: one task of a Slurm array
# each (scripts/test_cpu.sbatch). A login node is not for test suites.
#
#   scripts/cpu_families.sh [family ...]        # default: every checkpoint made
#   SBATCH_ARGS="-p <partition> -c 8" scripts/cpu_families.sh
#
# The jobs run a snapshot of the committed code (scripts/snapshot.sh).
#
# Logs: logs/witt-cpu-<job id>-<task>.out, the last line of each the result.
set -euo pipefail
cd "$(dirname "$0")/.."
SBATCH_ARGS=${SBATCH_ARGS:--p berzelius-cpu -c 8}
export WITT_SRC=${WITT_SRC:-$(scripts/snapshot.sh)}
families=("$@")
[ ${#families[@]} -gt 0 ] || families=($(ls models/tiny | grep -v '\.json$'))
export WITT_FAMILIES="${families[*]}"
export WITT_NODE=${WITT_NODE:-$(command -v node || true)}   # the tests of the Node.js interface need it
# shellcheck disable=SC2086
sbatch $SBATCH_ARGS --array="0-$((${#families[@]} - 1))" scripts/test_cpu.sbatch
