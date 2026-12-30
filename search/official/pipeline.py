"""One serial search stream, bounded independent CPU scoring jobs. No data sharing across groups."""

import gc, multiprocessing as mp, time, math
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import numpy as np
import runner
from storage import (
    read_inputs,
    read,
    write,
    file_id,
    score_id,
    validate,
    exclusive,
    must,
    ROOT,
    STEPS, RUNS,
)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def init_worker():
    global XY
    XY, _ = read_inputs()
    for n in STEPS:
        runner.states(n)


def score(folder, key, ids, lo, seed):
    data = read(folder / "routes.npz", key)
    validate(data, ids, XY)
    must(int(data["seed"]) == seed, "轨迹种子不符")
    runner.evaluate_batch(folder, key, data, XY, lo)
    gc.collect()
    return verify(folder, key, len(ids))


def verify(p, key, n):
    a = read(p / "scores.npz", key)
    must(
        str(a["code"]) == score_id()
        and str(a["log"]) == file_id(p / "decisions.csv.gz")
        and str(a["routes"]) == file_id(p / "routes.npz"),
        "轨迹、日志或评分来源不匹配 " + p.name,
    )
    must(
        a["values"].shape == (3, n, 7, RUNS, 4, 2) and np.isfinite(a["values"]).all(),
        "批次评分不完整",
    )
    return float(a["scoring"])


def pipeline(folder, cfg, workers, progress, *, pause=0):
    import search

    todo = {}
    batches = cfg["batches"]
    total = len(batches)
    checked = 0
    newly = 0
    started = time.monotonic()
    model = None
    must(workers in (1, 2, 3, 4), "CPU 进程数越界")
    must(not pause or cfg["mode"] == "bench", "中断测试只用于自检")

    def drain(block=False):
        nonlocal checked
        if not todo:
            return
        done, _ = wait(todo, timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for f in done:
            i = todo.pop(f)
            seconds = f.result()
            checked += 1
            log(f"评价完成 {checked}/{total} 批（第 {i + 1} 批，CPU {seconds:.1f} 秒）")

    with exclusive(folder):
        if (folder / "manifest.json").exists():
            must(
                runner.load_plan(folder) == cfg,
                "运行环境、设备、种子、输入或批量不同，已保留旧文件并停止。",
            )
        else:
            must(
                not any(
                    q.name not in (".lock", "timing_plan.json")
                    and not q.name.startswith(".tmp-")
                    for q in folder.iterdir()
                ),
                "已有数据但缺少清单，停止以免混用。",
            )
            write(folder / "manifest.json", cfg)
        xy, groups = read_inputs()
        must(cfg["ids"] == groups[: len(cfg["ids"])].tolist(), "样本与固定编号不符")
        search.setup(cfg["device"], 1)
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=init_worker,
        ) as pool:
            for i, (lo, hi) in enumerate(batches):
                drain()
                while len(todo) >= workers * 2:
                    drain(True)
                p = folder / f"b{i:04}"
                key = cfg["id"] + "-" + str(i)
                seed = cfg["seed"] + lo
                ids = groups[lo:hi]
                if (p / "routes.npz").exists():
                    if (p / "scores.npz").exists() and (
                        p / "decisions.csv.gz"
                    ).exists():
                        verify(p, key, hi - lo)
                        checked += 1
                        log(f"已核验并复用第 {i + 1}/{total} 批")
                        continue
                    log(f"复用第 {i + 1} 批搜索轨迹，补做评价")
                else:
                    if model is None:
                        model = search.solver(cfg["device"])
                    log(f"搜索第 {i + 1}/{total} 批，{4 * (hi - lo)} 张地图")
                    if not search.rollout(model, xy, ids, seed, p, key, pause):
                        return False
                    newly += 1
                todo[pool.submit(score, p, key, ids, lo, seed)] = i
                if newly:
                    per = (time.monotonic() - started) / newly
                    eta = per * (total - i - 1)
                    msg = f"搜索进度 {4 * hi}/{4 * len(cfg['ids'])} 张，评价已完成 {checked}/{total} 批。按当前进度余下搜索约 {eta / 60:.1f} 分钟，另需等待评分和打包。"
                    log(msg)
                    progress(msg)
            while todo:
                drain(True)
    must(checked == total, "评价未完成")
    return True
