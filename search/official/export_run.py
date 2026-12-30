"""Post-run checks. Make a small analysis ZIP first and an independent raw archive next."""

import csv, json, time, hashlib, zipfile
from pathlib import Path
import numpy as np
from storage import must, read, file_id, atomic, write, ROOT, STEPS, read_inputs, RUNS, ROUNDS, PAIRS
from report import summarize, table
from pipeline import log
from scoring import METHODS
import runner


def pack(target, entries):
    with atomic(target) as tmp:
        with zipfile.ZipFile(
            tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
        ) as z:
            digest = []
            for f, arc in entries:
                z.write(f, arc)
                digest.append(f"{file_id(f)}  {arc}\n")
            z.writestr("CONTENTS.sha256", "".join(digest))
        with zipfile.ZipFile(tmp) as z:
            must(z.testzip() is None, "ZIP 校验失败")
    log(f"文件已通过完整性检查 {target.name}，{target.stat().st_size / 2**20:.1f} MiB")


def pack_raw(folder, cfg, out):
    prefix = "runs/" + cfg["mode"] + "/"
    entries = [
        (folder / n, prefix + n)
        for n in [
            "manifest.json",
            "timing_plan.json",
            "runtime.json",
            "verification.json",
        ]
    ]
    for i in range(len(cfg["batches"])):
        for n in ["routes.npz", "scores.npz", "decisions.csv.gz"]:
            p = f"b{i:04}/" + n
            entries.append((folder / p, prefix + p))
    pack(out, entries)


def grouped(folder, cfg):
    for i, (lo, hi) in enumerate(cfg["batches"]):
        v = read(folder / f"b{i:04}" / "scores.npz", cfg["id"] + "-" + str(i))["values"]
        for j, n in enumerate(STEPS):
            for g in range(hi - lo):
                for r in range(RUNS):
                    m = v[j, g, :, r].mean(1)
                    yield [n, lo + g, int(lo + g < 108), r, *m[:, 0], *m[1:, 1]]


def export(folder, output, progress):
    cfg = runner.load_plan(folder)
    full = cfg["mode"] == "formal"
    _, groups = read_inputs()
    n = len(cfg["ids"])
    must(
        (full and n == 2500 and cfg["device"] == "cuda" and cfg["seed"] == 1234)
        or (cfg["mode"] == "bench" and n <= 108 and cfg["seed"] == 171203),
        "不能将非正式数据作为正式结果",
    )
    must(
        tuple(cfg["steps"]) == STEPS and np.array_equal(cfg["ids"], groups[:n]),
        "样本或节点不符",
    )
    must(
        cfg["batches"] == [list(t) for t in runner.chunks(n, cfg["batch_size"])],
        "批次划分不完整",
    )
    progress("正在核对轨迹和评分，并生成汇总。")
    summarize(folder, cfg)
    tab = folder / "summary"
    stats = json.loads((tab / "run.json").read_text())
    must(
        stats["single_map_calls"] == 16000 * n and stats["maps"] == 4 * n,
        "搜索次数不符",
    )
    cells = 0
    for name, count in [
        ("methods", 42 if full else 21),
        ("effects", 36 if full else 18),
        ("maps", n * 4 * 7 * 3),
        ("timing", len(cfg["batches"])),
        ("order_effects", 18 if full else 9),
    ]:
        with (tab / (name + ".csv")).open(encoding="utf-8-sig", newline="") as file:
            r = csv.DictReader(file)
            k = 0
            for row in r:
                k += 1
                if name == "effects" and full:
                    must(
                        all(
                            np.isfinite(float(row[t]))
                            for t in ("delta_G_pp", "lo95", "hi95")
                        ),
                        "缺少重采样区间",
                    )
                    cells += 1
            must(k == count, name + " 行数不对")
    table(
        tab / "group_run.csv",
        [
            "step",
            "group",
            "prior_record",
            "training_run",
            *("L_" + k for k in METHODS),
            *("G_" + k for k in METHODS[1:]),
        ],
        grouped(folder, cfg),
    )
    with (tab / "group_run.csv").open(encoding="utf-8-sig", newline="") as f:
        must(sum(1 for _ in csv.DictReader(f)) == n * len(STEPS) * RUNS, "分组训练结果行数错误")
    write(
        folder / "verification.json",
        dict(
            status="PASS",
            formal=full,
            maps=4 * n,
            groups=n,
            matched_trajectories=16 * n,
            steps=STEPS,
            methods=METHODS,
            training_runs=RUNS, training_rounds=ROUNDS, paired_orders=PAIRS,
            intervals=cells,
            bootstrap=stats["bootstrap"],
            manifest=cfg["id"],
        ),
    )
    output.mkdir(exist_ok=True, parents=True)
    entries = [
        (p, "summary/" + p.name)
        for p in sorted(tab.iterdir())
        if p.suffix in (".csv", ".json")
    ]
    entries.extend(
        (folder / p, p)
        for p in [
            "manifest.json",
            "verification.json",
            "timing_plan.json",
            "runtime.json",
        ]
    )
    entries.extend(
        (ROOT / p, p)
        for p in [
            "official_sources.json",
            "inputs.json",
            "P17D1_protocol.json",
            "SHA256SUMS.txt",
            "README.md",
            "inputs/map_ids.csv",
            "inputs/groups.csv",
        ]
    )
    prefix = "P17D1" if full else "CHECK_ONLY"
    pack(output / (prefix + "_results.zip"), entries)
    progress(prefix + "_results.zip 已就绪，正在打包原始轨迹。")
    pack_raw(folder, cfg, output / (prefix + "_raw.zip"))
    files = [output / (prefix + "_" + kind + ".zip") for kind in ["results", "raw"]]
    with atomic(output / (prefix + "_SHA256.txt")) as tmp:
        with tmp.open("w", encoding="utf-8") as h:
            for p in files:
                d = hashlib.sha256()
                with p.open("rb") as f:
                    for data in iter(lambda: f.read(1024 * 1024), b""):
                        d.update(data)
                h.write(f"{d.hexdigest()}  {p.name}\n")
    log(f"全部完成，请下载 {output} 内的 {prefix}_results.zip 和 {prefix}_raw.zip。")
