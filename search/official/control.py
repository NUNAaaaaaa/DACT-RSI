"""Detached supervisor. This file intentionally uses only the Python standard library."""

import fcntl, hashlib, os, shutil, subprocess, sys, time, traceback, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
STATUS = ROOT / "status.txt"
LOG = ROOT / "run.log"


def status(text):
    f = ROOT / (".status-%d" % os.getpid())
    f.write_text(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n", encoding="utf-8")
    f.replace(STATUS)
    print(text, flush=True)


def checked():
    for line in Path("SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        digest, rel = line.split("  ", 1)
        if hashlib.sha256(Path(rel).read_bytes()).hexdigest() != digest:
            raise ValueError(
                "文件校验失败 " + rel + "。请将原压缩包重新解压到同一目录，保留 runs。"
            )


def env_python(mode):
    from gpu_setup import choose

    exe = choose(mode, status)
    print("使用 Python", exe, flush=True)
    return exe


def dispatch(mode, fd):
    try:
        status("正在检查文件和依赖。命令 " + mode)
        checked()
        if mode not in ("selftest", "repack") and shutil.which("nvidia-smi"):
            subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,memory.free",
                    "--format=csv",
                ],
                timeout=20,
            )
        exe = env_python(mode)
        task = "check" if mode == "install" else mode
        code = subprocess.call([exe, "-B", "-u", "linux_job.py", task], pass_fds=(fd,))
        if code != 0:
            raise RuntimeError("子进程退出码 " + str(code) + "。请查看 run.log。")
        end = dict(
            check="CUDA 预检通过。未启动正式实验。",
            bench="批量测速完成。执行 bash start.sh 运行全量。",
            selftest="CPU 自检完成。仅 4 张，非正式实验。",
            run="正式实验已完成。请下载 download 文件夹。",
            repack="已重新生成正式结果包。",
        )
        status("DONE  " + end[task])
        return 0
    except BaseException as e:
        traceback.print_exc()
        status("FAILED  " + str(e) + "  保留 runs 目录。")
        return 1


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "_job":
        return dispatch(sys.argv[2], int(sys.argv[3]))
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if len(sys.argv) > 2 or mode not in (
        "status",
        "check",
        "bench",
        "run",
        "selftest",
        "repack",
        "install",
    ):
        print("bash start.sh [run|status|log|check|bench|repack|install|selftest]")
        return 2
    with open(".job.lock", "a+b") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            active = False
        except BlockingIOError:
            active = True
        if mode == "status" or active:
            print("正在运行，未重复启动。" if active else "当前没有后台任务。")
            if STATUS.exists():
                print(STATUS.read_text(encoding="utf-8").strip())
            if LOG.exists():
                print(
                    "\n".join(
                        LOG.read_text(encoding="utf-8", errors="replace").splitlines()[
                            -9:
                        ]
                    )
                )
            return 0
        if mode == "run" and all(
            (ROOT / "download" / name).is_file()
            for name in ("P17D1_results.zip", "P17D1_raw.zip", "P17D1_SHA256.txt")
        ):
            print(
                "已有完整结果，请查看 download/。如需从缓存重建请执行 bash start.sh repack。"
            )
            return 0
        with LOG.open("ab", buffering=0) as out:
            out.write(
                (
                    "\n--- "
                    + time.strftime("%Y-%m-%d %H:%M:%S")
                    + "  "
                    + mode
                    + " ---\n"
                ).encode()
            )
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    "control.py",
                    "_job",
                    mode,
                    str(lock.fileno()),
                ],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock.fileno(),),
            )
            print(f"后台任务已提交 PID {proc.pid}。工作目录 {ROOT}")
            print("检查进度  bash start.sh status     持续查看  bash start.sh log")
            print("请检查 run.log 中的设备及启动结果，完成前勿关闭服务器。")
            return 0


if __name__ == "__main__":
    sys.exit(main())
