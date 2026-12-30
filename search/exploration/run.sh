#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${JOBS:-4}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f inputs/tsp_100_10000.pkl && test -f formal/manifest.json || { echo '请先按 README.md 放置 inputs 和 formal 目录'; exit 1; }
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp -shared -fPIC replay.cpp -o libreplay.so
"${RSI_PYTHON:-python}" -B features.py "$OMP_NUM_THREADS"
"${RSI_PYTHON:-python}" -B replay.py
"${RSI_PYTHON:-python}" -B analyze.py
"${RSI_PYTHON:-python}" -B check.py
