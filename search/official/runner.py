"""Run one official-data experiment without changing the archived project."""

import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import argparse, csv, gzip, json, multiprocessing, platform, time, sys
from pathlib import Path
from storage import *
from scoring import (
    METHODS,
    DETAIL,
    METRIC,
    states,
    engine_for,
    evaluate,
    selection_comparison,
)
from report import summarize
from sample_plan import sample


def plan(mode, xy, groups, device, size, threads, torch, bench_groups=None):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    must(
        device != "cuda" or torch.cuda.is_available(),
        "CUDA 不可用，请检查驱动和 PyTorch。",
    )
    size = size or (16 if device == "cuda" else 1)
    must(1 <= size <= 64, "批量为 1 至 64 组")
    n = 2500 if mode == "formal" else (bench_groups or min(size, 16))
    ids = sample(groups) if mode=='subset' else groups[:n]
    n=len(ids)
    cfg = dict(
        mode=mode,
        device=device,
        hardware=(
            torch.cuda.get_device_name(0) if device == "cuda" else platform.machine()
        ),
        threads=threads,
        batch_size=size,
        os=platform.system(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        seed=1234 if mode in ("formal","subset") else 171203,
        steps=list(STEPS),
        inputs=PIN,
        training_runs=RUNS, training_rounds=ROUNDS, paired_orders=PAIRS,
        search=search_id(),
        ids=ids.tolist(),
        batches=[list(t) for t in chunks(n, size)],
        sampler="torch.multinomial",
        sampling_order="group/map/route",
    )
    cfg["id"] = sha(serial(cfg).encode())
    return cfg


def load_plan(folder):
    cfg = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    sig = cfg.pop("id")
    must(sig == sha(serial(cfg).encode()) and cfg["inputs"] == PIN, "运行清单损坏")
    cfg["id"] = sig
    return cfg


def evaluate_batch(folder, key, data, xy, lo):
    start = time.perf_counter()
    rows = []
    timing = np.zeros(3)
    log = folder / "decisions.csv.gz"
    with atomic(log) as path, gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "step",
                "group",
                "method",
                "run",
                *DETAIL,
                *METRIC,
                *[f"length{i}" for i in range(4)],
                *[f"G{i}" for i in range(4)],
            ]
        )
        for n in STEPS:
            eng = engine_for(data, xy, n)
            scores = []
            for g in range(len(data["ids"])):
                row, times = evaluate(eng, g, n, w, lo + g)
                scores.append(row)
                timing += times
            rows.append(scores)
    save(
        folder / "scores.npz",
        key,
        values=np.array(rows),
        seconds=data["seconds"],
        peak=data["peak_bytes"],
        scoring=time.perf_counter() - start,
        method_times=timing,
        log=file_id(log),
        routes=file_id(folder / "routes.npz"),
        code=score_id(),
    )


def selection(folder, key, data, xy):
    scores = read(folder / "scores.npz", key)
    must(
        str(scores["routes"]) == file_id(folder / "routes.npz")
        and str(scores["code"]) == score_id(),
        "评分与轨迹或代码不同，先 rescore",
    )
    results = []
    for i, n in enumerate(STEPS):
        eng = engine_for(data, xy, n)
        results.append(
            selection_comparison(eng, n, len(data["ids"]), scores["values"][i])
        )
    save(
        folder / "selection.npz",
        key,
        scores=file_id(folder / "scores.npz"),
        **{k: np.array([q[k] for q in results]) for k in results[0]},
    )


MODEL = None


def initialize(folder, cmd, pause):
    global CFG, XY, FOLDER, CMD, PAUSE, MODEL
    FOLDER = folder
    CFG = load_plan(folder)
    CMD = cmd
    PAUSE = pause
    XY, groups = read_inputs()
    must(np.array_equal(CFG["ids"], sample(groups) if CFG["mode"]=="subset" else groups[: len(CFG["ids"])]), "编号不符")
    MODEL = None
    if cmd == "run":
        import search

        search.setup(CFG["device"], CFG["threads"])


def process(i):
    global MODEL
    cfg = CFG
    lo, hi = cfg["batches"][i]
    ids = np.asarray(cfg["ids"][lo:hi])
    key = cfg["id"] + "-" + str(i)
    folder = FOLDER / f"b{i:04}"
    routes = folder / "routes.npz"
    scores = folder / "scores.npz"
    if not routes.exists():
        print(f'开始搜索第 {i+1}/{len(cfg["batches"])} 批，组 {lo}–{hi-1}', flush=True)
        must(CMD == "run", f"第 {i} 批轨迹缺失，先运行 run")
        import search

        if MODEL is None:
            MODEL = search.solver(cfg["device"])
        if not search.rollout(MODEL, XY, ids, cfg["seed"] + lo, folder, key, PAUSE):
            return False
    data = read(routes, key)
    validate(data, ids, XY)
    if CMD == "selection":
        must(scores.is_file(), "尚未评分")
        more = folder / "selection.npz"
        if not more.is_file() or str(read(more, key)["scores"]) != file_id(scores):
            selection(folder, key, data, XY)
    elif (
        CMD == "rescore"
        or not scores.exists()
        or not (folder / "decisions.csv.gz").exists()
    ):
        evaluate_batch(folder, key, data, XY, lo)
    else:
        m = read(scores, key)
        must(
            str(m["routes"]) == file_id(routes)
            and str(m["code"]) == score_id()
            and str(m["log"]) == file_id(folder / "decisions.csv.gz"),
            "已完成批次校验失败，请执行 rescore",
        )
    if (folder / "progress.npz").is_file() and routes.is_file():
        (folder / "progress.npz").unlink()
    print(f'完成批次 {i+1}/{len(cfg["batches"])}，组 {lo}–{hi-1}', flush=True)
    return True


def run(args):
    cmd = args.command
    xy, groups = read_inputs()
    if cmd == "check":
        for n in STEPS:
            states(n)
        print(
            "PASS 官方 10,000 张地图，2,500 组，三个步数各 16 次训练（8 对顺序），每次 32 轮，文件与状态核对通过。"
        )
        return
    folder = (args.output or ROOT / "runs" / args.mode).resolve()
    must(
        args.bench_groups is None
        or (args.mode == "bench" and 1 <= args.bench_groups <= 108),
        "测速只能使用有早期记录的前 1 至 108 组",
    )
    must(args.jobs > 0 and args.threads > 0, "并行数必须为正整数")
    must(
        not args.pause_at
        or (cmd == "run" and args.mode == "bench" and 1 <= args.pause_at < 1000),
        "暂停测试只允许用于测速，步数在 1 到 999 之间",
    )
    with exclusive(folder):
        manifest = folder / "manifest.json"
        if cmd == "run":
            import torch

            cfg = plan(
                args.mode,
                xy,
                groups,
                args.device,
                args.batch_groups,
                args.threads,
                torch,
                args.bench_groups,
            )
            must(cfg["device"] != "cuda" or args.jobs == 1, "单卡 CUDA 请使用 --jobs 1")
            if manifest.is_file():
                must(
                    load_plan(folder) == cfg,
                    "搜索配置、批量、设备或环境已变化。恢复原环境，或用 --output 指向新目录。",
                )
            else:
                must(
                    not any(f.name != ".lock" for f in folder.iterdir()),
                    "目录不为空，拒绝混用",
                )
                write(manifest, cfg)
        else:
            cfg = load_plan(folder)
        must(
            cfg["mode"] == args.mode
            and (
                len(cfg["ids"]) == 2500
                if args.mode == "formal"
                else (len(cfg["ids"])==64 if args.mode=="subset" else 1 <= len(cfg["ids"]) <= 108)
            )
            and np.array_equal(cfg["ids"], sample(groups) if args.mode=="subset" else groups[: len(cfg["ids"])]),
            "运行模式/编号不符",
        )
        print(
            "种子",
            cfg["seed"],
            "| 每批最多",
            cfg["batch_size"],
            "组 | 共",
            len(cfg["batches"]),
            "批",
            flush=True,
        )
        print(
            "官方 tsp_100_10000.pkl |",
            "测速，不作结论" if args.mode == "bench" else ("正式子集" if args.mode=="subset" else "正式全量"),
            len(cfg["ids"]) * 4,
            "张 | 100 / 500 / 1,000 步 |",
            cfg["device"],
            cfg["hardware"],
            "|",
            folder,
            flush=True,
        )
        if cmd not in ("summary", "selection-summary"):
            n = len(cfg["batches"])
            if args.jobs > 1 and n > 1:
                ctx = multiprocessing.get_context("spawn")
                with ctx.Pool(
                    min(n, args.jobs), initializer=initialize, initargs=(folder, cmd, 0)
                ) as pool:
                    for done in pool.imap_unordered(process, range(n)):
                        must(done, "意外中断")
            else:
                initialize(folder, cmd, args.pause_at)
                for i in range(n):
                    if not process(i):
                        print("已保存断点，移除 --pause-at 并重跑相同命令继续。")
                        return
        summarize(folder, cfg, cmd in ("selection", "selection-summary"))


def main():
    p = argparse.ArgumentParser(description="DACT 官方 TSP100 数据测试")
    p.add_argument(
        "command",
        choices=[
            "run",
            "check",
            "rescore",
            "summary",
            "selection",
            "selection-summary",
        ],
        nargs="?",
        default="run",
    )
    p.add_argument("--mode", choices=["bench", "formal","subset"], default="bench")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--batch-groups", type=int, default=0, help="每批组数，默认 CPU 1，CUDA 16"
    )
    p.add_argument(
        "--bench-groups", type=int, help="仅测速，从早期已登记的前 108 组中依序选取"
    )
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--pause-at", type=int, default=0)
    if not __debug__:
        p.error("请不要用 -O 启动")
    args = p.parse_args()
    start = time.monotonic()
    run(args)
    print(f"本次命令用时 {time.monotonic()-start:.2f} 秒。", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已中断。下次用相同命令从最近完整断点继续。")
        sys.exit(130)
