"""GPU-only formal job, with an explicit CPU self-test confined to prior maps."""

import os, sys, time, platform, shutil, json
from pathlib import Path
import runner, storage, pipeline, export_run
from storage import ROOT, must, write, read_inputs, STEPS
from pipeline import log

STATE = ROOT / "status.txt"


def status(msg):
    with storage.atomic(STATE) as temp:
        temp.write_text(
            time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n", encoding="utf-8"
        )


def report(msg):
    log(msg)
    status(msg)


def save_elapsed(folder, started, prev, workers):
    elapsed = time.monotonic() - started
    write(
        folder / "runtime.json",
        dict(
            last_session_seconds=elapsed,
            recorded_sessions_seconds=prev + elapsed,
            workers=workers,
            clock="Measured through scoring. Prior interrupted sessions counted through last recorded checkpoint. Excludes final export and idle time.",
            cpu_count=os.cpu_count(),
            host_os=platform.system(),
        ),
    )


def main(task):
    if not __debug__:
        raise RuntimeError("请不要用 python -O")
    selftest = task == "selftest"
    mode = "bench" if selftest else "formal"
    folder = ROOT / "runs" / mode
    output = ROOT / ("check_output" if selftest else "download")
    if task == "repack":
        export_run.export(folder, output, report)
        return
    started = time.monotonic()
    import torch, calibrate

    device = "cpu" if selftest else "cuda"
    report("正在核对官方地图、权重、冻结的 RSI 状态及运行设备。")
    xy, groups = read_inputs()
    for n in STEPS:
        runner.states(n)
    info = calibrate.hardware(device)
    log(str(info))
    if task == "check":
        import search

        search.setup("cuda", 1)
        check = calibrate.trial(
            "cuda", xy, groups[:1], steps=6, loops=1, verify_steps=4
        )
        log("GPU 预检完成，正式实验未启动。")
        return
    if not selftest:
        must(
            shutil.disk_usage(ROOT).free
            > (1 if (folder / "manifest.json").is_file() else 10) * 2**30,
            "运行盘剩余空间不足，首次运行建议预留 10 GiB。",
        )
    folder.mkdir(exist_ok=True, parents=True)
    choice = folder / "timing_plan.json"
    if choice.is_file():
        plan = json.loads(choice.read_text())
        must(plan["hardware"] == info, "软件版本或 GPU 不一致，原结果保持不变。")
        log("沿用先前的批量和实现。")
    else:
        must(
            not (folder / "manifest.json").exists(),
            "已有正式数据但缺少 timing_plan.json",
        )
        if selftest:
            plan = dict(
                hardware=info,
                chosen=dict(batch=1, cached=True),
                tests=[],
                note="CPU test only",
            )
        else:
            report("正在测试批量和核对第一层优化，只使用早期登记过的地图。")
            plan = calibrate.tune()
        write(choice, plan)
    if task == "bench":
        log("测速已完成。执行 bash start.sh 开始全量。")
        return
    b = plan["chosen"]["batch"]
    if plan["chosen"]["cached"]:
        import fast_dact

        fast_dact.enable()
    cfg = runner.plan(mode, xy, groups, device, b, 1, torch, 1 if selftest else None)
    cfg.pop("id")
    cfg.update(
        first_layer_cache=plan["chosen"]["cached"],
        pipeline_version=storage.fingerprint(
            [
                ROOT / x
                for x in (
                    "runner.py",
                    "pipeline.py",
                    "linux_job.py",
                    "scoring.py",
                    "storage.py",
                )
            ]
        ),
        score_version=storage.score_id(),
    )
    cfg["id"] = storage.sha(storage.serial(cfg).encode())
    workers = 1 if selftest else min(3, max(1, len(os.sched_getaffinity(0)) - 2))
    prev = 0.0
    if (folder / "runtime.json").exists():
        prev = json.loads((folder / "runtime.json").read_text())[
            "recorded_sessions_seconds"
        ]

    def track(msg):
        save_elapsed(folder, started, prev, workers)
        status(msg)

    log(
        "CPU 自检 4 张，不计入正式结果。"
        if selftest
        else f"正式全量 10,000 张，RSI 和固定采集各 16 次 × 32 轮（8 对顺序），每批 {b} 组，单卡搜索，{workers} 个 CPU 评价进程。"
    )
    must(pipeline.pipeline(folder, cfg, workers, track), "意外中断")
    save_elapsed(folder, started, prev, workers)
    export_run.export(folder, output, report)


if __name__ == "__main__":
    main(sys.argv[1])
