#!/usr/bin/env bash
# Run from an activated Python 3.11 environment on a compute server.
# The default mode only reads archived predictions. No local fit is required.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$#" == 0 || "${1:-}" == "--verify-only" ]]; then
    exec python3 verify.py
fi
if [[ "$#" != 1 || "$1" != "--server-fit" ]]; then
    echo 'Usage: bash tools/run_analysis.sh [--verify-only | --server-fit]' >&2
    exit 2
fi
if [[ "$(uname -s)" == Darwin ]]; then
    echo 'Run --server-fit on the compute server. Use python3 verify.py on this Mac.' >&2
    exit 2
fi
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONWARNINGS=error::RuntimeWarning
export MPLCONFIGDIR="$PWD/.build/mpl"
mkdir -p .build
target=$(mktemp -d .build/run-XXXXXXXX)
echo "Saving the independent run in $target"
date -u
python3 -V
python3 -m pip check
python3 -m src.fetch
python3 -m pytest -q tests
python3 -u -m src.analysis --jobs "${JOBS:-2}" --out "$target/results"
python3 -u -m src.extension --server-fit --out "$target/results/extension"
python3 -m src.explore --results "$target/results"
python3 verify.py --results "$target/results"
python3 -m src.figures --results "$target/results" --out "$target/figures"
date -u
echo "Finished. Archived results/ and figures/ were left unchanged."
