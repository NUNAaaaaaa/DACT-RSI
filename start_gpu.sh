#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$(uname -s)" != Linux ]; then echo '完整搜索需要 Linux 和 NVIDIA CUDA。'; exit 1; fi
command -v g++ >/dev/null || { echo '请安装带 OpenMP 的 g++。'; exit 1; }
py="${PYTHON:-python3}"
"$py" - <<'PY'
import sys
if sys.version_info[:2] < (3,11): sys.exit('请使用 Python 3.12。')
try: import torch
except ImportError: sys.exit('当前 Python 未安装 PyTorch。请激活 CUDA 环境。')
if not torch.cuda.is_available(): sys.exit('当前环境无法使用 CUDA，请检查驱动和 GPU 分配。')
print(torch.__version__, torch.cuda.get_device_name(0))
PY
if ! "$py" -c 'import matplotlib,numpy,fontTools; assert numpy.__version__=="2.3.5" and matplotlib.__version__=="3.10.8"' >/dev/null 2>&1; then
    "$py" -m venv --system-site-packages .venv-gpu
    py=.venv-gpu/bin/python
    "$py" -m pip install --only-binary=:all: -r requirements.txt
fi
"$py" -B -u run.py gpu --jobs "${JOBS:-3}" 2>&1 | tee -a gpu.log
