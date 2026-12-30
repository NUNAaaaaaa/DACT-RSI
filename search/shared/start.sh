#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
if [ "${1:-}" = log ]; then
  exec tail -n 30 -F run.log
fi
if [ -n "${PYTHON:-}" ]; then
  exec "$PYTHON" -B control.py "$@"
fi
fallback=""
for candidate in python python3.12 /opt/conda/bin/python /opt/anaconda3/bin/python "$HOME/anaconda3/bin/python" "$HOME/miniconda3/bin/python" python3 python3.11 python3.10 python3.13; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys;sys.exit(not (3,10)<=sys.version_info[:2]<=(3,13))' >/dev/null 2>&1; then
    if [ -z "$fallback" ]; then fallback="$candidate"; fi
    if "$candidate" -B -c 'import importlib.util as u,sys;sys.exit(not all(u.find_spec(m) for m in ("torch","numpy")))' >/dev/null 2>&1; then
      exec "$candidate" -B control.py "$@"
    fi
  fi
done
if [ -n "$fallback" ]; then exec "$fallback" -B control.py "$@"; fi
echo '需要 Python 3.10 至 3.13。请激活已装好 PyTorch GPU 版的环境。' >&2
exit 1
