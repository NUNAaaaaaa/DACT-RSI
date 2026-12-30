"""Linux/RTX 4090PLUS bootstrap. Use a validated CUDA build or a private venv."""

from pathlib import Path
import ctypes, os, platform, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".env-4090PLUS"
PY = LOCAL / "bin/python"
INDEX = "https://download.pytorch.org/whl/cu124"


def driver_check():
    # Check for an assigned device without importing torch from a mismatched image.
    try:
        drv = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int()
        rc = drv.cuInit(0)
        if rc or drv.cuDeviceGetCount(ctypes.byref(count)) or count.value < 1:
            raise RuntimeError(f"CUDA 驱动初始化失败或未分配 GPU（cuInit={rc}）。")
    except OSError as e:
        raise RuntimeError(
            "未找到 NVIDIA 驱动接口，请确认租用的是 GPU 实例且容器能访问显卡。未下载依赖。"
        ) from e


PROBE = """
import sys
try:
    import torch
    import numpy as np
    print('Python',sys.version.split()[0], 'torch',torch.__version__,'框架 CUDA',torch.version.cuda,'NumPy',np.__version__)
    def v(s):return tuple(map(int,s.split('+')[0].split('.')[:2]))
    if v(torch.__version__)<(2,5) or not torch.version.cuda or v(torch.version.cuda)<(12,4) or v(np.__version__)<(1,24):
        print('此组合未达到本包为 RTX 4090PLUS 设定的版本要求。')
        sys.exit(10)
    sample=np.array([1.,2.],dtype=np.float32)
    if not np.array_equal(torch.from_numpy(sample).numpy(),sample):
        raise RuntimeError('PyTorch 与 NumPy 数据交换异常')
except Exception as e:
    print('依赖检查失败',type(e).__name__,str(e))
    sys.exit(10)
torch.cuda.init()
print('可见 GPU 0',torch.cuda.get_device_name(0),'计算能力',torch.cuda.get_device_capability(0),'编译架构',torch.cuda.get_arch_list())
if not torch.cuda.is_available():raise RuntimeError('CUDA 不可用')
x=torch.ones((64,64),device='cuda')
y=x@x
a=torch.multinomial(torch.softmax(y,dim=1),1)
torch.cuda.synchronize()
if not bool((y==64).all()) or a.shape!=(64,1):raise RuntimeError('GPU 运算预检失败')
print('GPU 矩阵运算与采样通过。')
"""


def probe(exe, env):
    return subprocess.run(
        [str(exe), "-B", "-u", "-c", PROBE], env=env, timeout=150
    ).returncode


def isolate():
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
        env.pop(key, None)
    env.update(
        PYTHONNOUSERSITE="1", PIP_NO_INPUT="1", VIRTUAL_ENV=str(LOCAL), TMPDIR=str(ROOT)
    )
    return env


def install(env, status):
    if not (3, 10) <= sys.version_info[:2] <= (3, 12) or platform.machine() != "x86_64":
        raise RuntimeError(
            "此备用安装需要 Linux x86_64 和 Python 3.10 至 3.12。建议使用镜像中的 Python 3.12。"
        )
    if shutil.disk_usage(ROOT).free < 20 * 2**30:
        raise RuntimeError(
            "请在运行目录所在盘预留 20 GiB，用于下载、临时文件和运行结果。"
        )
    status(
        "创建独立环境 .env-4090PLUS，将联网安装 PyTorch 2.5.1 cu124。不会替换系统 PyTorch。"
    )
    if not PY.exists() or not (LOCAL / "pyvenv.cfg").is_file():
        subprocess.run(
            [sys.executable, "-m", "venv", "--without-pip", str(LOCAL)],
            env=env,
            check=True,
        )
    if not (LOCAL / "pyvenv.cfg").is_file():
        raise RuntimeError("未找到独立环境，停止安装。")
    cmd = [str(PY), "-m", "pip"]
    if subprocess.run(cmd + ["--version"], env=env, capture_output=True).returncode:
        r = subprocess.run([str(PY), "-m", "ensurepip", "--upgrade"], env=env)
        if r.returncode:
            cmd = [sys.executable, "-m", "pip", "--python", str(PY)]
    pip = cmd + [
        "install",
        "--no-cache-dir",
        "--disable-pip-version-check",
        "--timeout",
        "90",
        "--retries",
        "3",
        "--only-binary=:all:",
    ]
    numpy = "numpy==1.26.4"
    subprocess.run(pip + [numpy], env=env, check=True)
    status("正在下载和安装 CUDA 12.4 版 PyTorch 及所需库，首次安装需要数 GB。")
    subprocess.run(
        pip + ["torch==2.5.1+cu124", "--index-url", INDEX], env=env, check=True
    )


def choose(mode, status):
    if mode in ("selftest", "repack"):
        exe = PY if PY.is_file() else Path(sys.executable)
        if exe == PY:
            clean = isolate()
            os.environ.clear()
            os.environ.update(clean)
        return str(exe)
    driver_check()
    clean = isolate()
    if PY.is_file():
        code = probe(PY, clean)
        if code == 0:
            os.environ.clear()
            os.environ.update(clean)
            return str(PY)
        if code != 10:
            raise RuntimeError(
                "独立环境的 GPU 运算失败。请保留 run.log，核对驱动和 GPU 分配。"
            )
    if mode != "install":
        code = probe(sys.executable, os.environ.copy())
        if code == 0:
            status("镜像环境通过 GPU 预检，直接复用，无需下载。")
            return sys.executable
        if code != 10:
            raise RuntimeError(
                "镜像框架版本符合要求，但 GPU 计算失败。请核查驱动和容器。可用 bash start.sh install 单独安装并预检。"
            )
        raise RuntimeError(
            "依赖未通过检查，未联网下载。请激活镜像自带的 Python 3.12 环境再试。"
            "如确需独立安装且允许联网，请执行 bash start.sh install。"
        )
    install(clean, status)
    if probe(PY, clean) != 0:
        raise RuntimeError("安装后的 GPU 预检未通过，未启动正式实验。请检查 run.log。")
    os.environ.clear()
    os.environ.update(clean)
    return str(PY)
