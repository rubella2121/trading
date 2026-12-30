#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/paper-lab-mpl"
if [[ -d ../.paper-libs ]]; then
    export PYTHONPATH="../.paper-libs${PYTHONPATH:+:$PYTHONPATH}"
fi
test -f paper/journal.json
python v2paper.py
