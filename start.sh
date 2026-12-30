#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONUTF8=1 PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH
echo "准备运行环境…"
py=""
for candidate in "${PYTHON:-}" .venv/bin/python python3.12 python3 python3.13 python3.11 python3.14; do
    if [ -n "$candidate" ] && "$candidate" -c 'import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,14)))' 2>/dev/null; then
        py="$candidate"
        break
    fi
done
if [ -z "$py" ]; then
    echo "请安装 64 位 Python 3.12，再运行 bash start.sh。" >&2
    exit 1
fi
if ! "$py" -c 'import numpy,matplotlib,fontTools; assert numpy.__version__=="2.3.5" and matplotlib.__version__=="3.10.8"' >/dev/null 2>&1; then
    if [ "$py" != .venv/bin/python ]; then
        "$py" -m venv .venv || { echo "请检查 Python 的 venv 组件及目录写入权限。" >&2; exit 1; }
    fi
    py=.venv/bin/python
    echo "正在安装依赖，首次安装需要联网。"
    "$py" -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.txt >setup.log 2>&1 || {
        tail -n 8 setup.log >&2
        exit 1
    }
fi
"$py" -B -u run.py
result=$(cat last-result.txt)
if [ -z "${CI:-}" ] && [ -z "${SSH_CONNECTION:-}" ]; then
    if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && command -v xdg-open >/dev/null; then
        xdg-open "$result" >/dev/null 2>&1 || true
    fi
fi
