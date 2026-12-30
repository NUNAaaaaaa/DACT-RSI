@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONOPTIMIZE="
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PY=.venv\Scripts\python.exe"
title DACT-RSI
echo 准备运行环境…
if exist "%PY%" goto ready
py -3.12 -m venv .venv >setup.log 2>&1
if not errorlevel 1 goto ready
py -3 -m venv .venv >>setup.log 2>&1
if not errorlevel 1 goto ready
python -m venv .venv >>setup.log 2>&1
if errorlevel 1 goto setupfail
:ready
"%PY%" -c "import sys;sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,14)))" >nul 2>&1
if errorlevel 1 goto setupfail
"%PY%" -c "import numpy,matplotlib,fontTools;assert numpy.__version__=='2.3.5' and matplotlib.__version__=='3.10.8'" >nul 2>&1
if not errorlevel 1 goto run
echo 正在安装依赖，首次安装需要联网。
"%PY%" -m pip install --only-binary=:all: -r requirements.txt >setup.log 2>&1
if errorlevel 1 goto installfail
:run
"%PY%" -B -u run.py
if errorlevel 1 goto runfail
set "RESULT="
set /p "RESULT="<last-result.txt
if not defined RESULT goto runfail
if not defined CI start "" explorer.exe "%CD%\%RESULT%"
exit /b 0
:setupfail
echo 无法启动 Python 环境。请使用 64 位 Python 3.12，并将工程解压到可写的新目录。
goto failed
:installfail
echo 依赖安装未完成。请检查网络，详情见 setup.log。
goto failed
:runfail
:failed
if not defined CI pause
exit /b 1
