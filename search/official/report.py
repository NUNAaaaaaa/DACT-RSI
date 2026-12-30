"""Aggregate cached results only; do not import PyTorch or perform new searches."""

from storage import *
from scoring import METHODS
import time


def table(path, header, rows):
    with atomic(path) as tmp, tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def intervals(delta, reps):
    # Shared bootstrap weights pair every method on runs and groups.
    # Runs s and s+8 use the same training groups and differ only in order.
    if delta.shape[1] == RUNS:
        delta = (delta[:, :PAIRS] + delta[:, PAIRS:]) / 2
    k, h, w = delta.shape
    values = delta.mean(axis=(1, 2))
    if not reps:
        return [(v, "", "") for v in values]
    rng = np.random.default_rng(271243)
    chunks_out = []
    for lo, hi in chunks(reps, 128):
        a = rng.multinomial(h, np.full(h, 1 / h), size=hi - lo) / h
        b = rng.multinomial(w, np.full(w, 1 / w), size=hi - lo) / w
        chunks_out.append(((a @ delta) * b).sum(-1))
    q = np.quantile(np.concatenate(chunks_out, 1), [0.025, 0.975], axis=1)
    return list(zip(values, *q))


def contrasts(scores, extra=None):
    # scores: groups, methods, runs, 4 maps, metrics
    g = scores.mean(axis=3).transpose(1, 2, 0, 3)
    length = g[:, :, :, 0]
    gain = g[:, :, :, 1]
    diffs = {
        "H0_vs_DACT": gain[3],
        "RSI_vs_DACT": gain[4],
        "RSI_vs_H0": gain[4] - gain[3],
        "RSI_vs_no_history": gain[4] - gain[5],
        "RSI_vs_fixed": gain[4] - gain[6],
        "RSI_vs_best4": gain[4] - gain[2],
    }
    if extra:
        for arm in ("R", "F"):
            for control in ("random", "all"):
                diffs[f"{arm}_gate_vs_{control}"] = (
                    extra[arm + "_gate"] - extra[arm + "_" + control]
                )
    return diffs


def summarize(folder, manifest, detail=False):
    label = manifest["mode"]
    full = label == "formal"
    sub = label=="subset"
    batches = manifest["batches"]
    score_batches = []
    elapsed = []
    parts = []
    for i, (lo, hi) in enumerate(batches):
        dest = folder / f"b{i:04}"
        key = manifest["id"] + "-" + str(i)
        p = dest / "routes.npz"
        q = dest / "scores.npz"
        must(
            p.is_file() and q.is_file(),
            "有未完成的批次，拒绝生成不完整汇总。请重新运行原命令。",
        )
        info = read(q, key)
        must(
            str(info["code"]) == score_id()
            and str(info["routes"]) == file_id(p)
            and str(info["log"]) == file_id(dest / "decisions.csv.gz"),
            "评价缓存或程序有变化，执行 rescore",
        )
        r = info["values"]
        must(
            r.shape == (3, hi - lo, len(METHODS), RUNS, 4, 2) and np.isfinite(r).all(),
            "评价结果不完整",
        )
        score_batches.append(r)
        elapsed.append(
            [
                i,
                lo,
                hi - 1,
                hi - lo,
                (hi - lo) * 16000,
                *map(float, [info["seconds"], info["scoring"], info["peak"]]),
                *info["method_times"].tolist(),
            ]
        )
        if detail:
            more = read(dest / "selection.npz", key)
            must(str(more["scores"]) == file_id(q), "消融结果与当前评分不一致")
            parts.append(more)
    values = np.concatenate(score_batches, axis=1)
    ids = np.array(manifest["ids"])
    must(
        values.shape[1] == len(ids)
        and (
            not full
            or (
                len(ids) == 2500
                and np.array_equal(np.sort(ids.ravel()), np.arange(10000))
            )
        ),
        "覆盖不完整",
    )
    out = folder / ("selection_summary" if detail else "summary")
    if full:
        subsets = [("all", 0), ("no_known_use", 108)]
    elif sub:
        must(ids.shape==(64,4) and np.unique(ids).size==256 and not set(ids.ravel()) & prior_ids(),"样本包含历史编号或重复")
        subsets=[("official_subset",0)]
    else:
        subsets = [("benchmark_only", 0)]
    rows = []
    effects = []
    by_order = []
    for label, skip in subsets:
        count = len(ids) - skip
        for j, step in enumerate(STEPS):
            dataset = values[j, skip:]
            mean = dataset.mean(axis=(0, 2, 3))
            for m, name in enumerate(METHODS):
                rows.append(
                    [label, count * 4, step, name, mean[m, 0], mean[m, 1] if m else ""]
                )
            extra = None
            if detail:
                extra = {
                    k: np.concatenate([p[k][j] for p in parts], axis=1)[:, skip:]
                    for k in (
                        "R_gate",
                        "F_gate",
                        "R_all",
                        "F_all",
                        "R_random",
                        "F_random",
                    )
                }
            ds = contrasts(dataset, extra)
            d = ds["RSI_vs_fixed"]
            parts_order = np.stack([d[:PAIRS], d[PAIRS:], d[PAIRS:] - d[:PAIRS]])
            for order, result in zip(("original8", "permuted8", "permuted_minus_original"),
                                      intervals(parts_order, 10000 if (full or sub) else 0)):
                by_order.append([label, count * 4, step, order, *result])
            for k, (avg, lo, hi) in zip(
                ds, intervals(np.stack(list(ds.values())), 10000 if (full or sub) else 0)
            ):
                effects.append([label, count * 4, step, k, avg, lo, hi])
    table(out / "order_effects.csv",
          ["sample", "maps", "steps", "RSI_vs_fixed", "delta_G_pp", "lo95", "hi95"],
          by_order)
    table(
        out / "methods.csv",
        ["sample", "maps", "steps", "method", "mean_length", "mean_G_percent"],
        rows,
    )
    table(
        out / "effects.csv",
        ["sample", "maps", "steps", "contrast", "delta_G_pp", "lo95", "hi95"],
        effects,
    )
    table(
        out / "timing.csv",
        [
            "batch",
            "group_start",
            "group_end",
            "groups",
            "single_forward_calls",
            "search_s",
            "evaluation_s",
            "gpu_peak_bytes",
            "RSI_shared_cache_s",
            "no_history_shared_cache_s",
            "fixed_shared_cache_s",
        ],
        elapsed,
    )
    old = prior_ids()
    table(
        out / "maps.csv",
        [
            "step",
            "group",
            "official_id",
            "prior_record",
            "method",
            "mean_length",
            "G_percent",
        ],
        (
            [
                step,
                g,
                int(index),
                int(index in old),
                name,
                float(avg[0]),
                float(avg[1]) if m else "",
            ]
            for j, step in enumerate(STEPS)
            for g, group in enumerate(ids)
            for slot, index in enumerate(group)
            for m, name in enumerate(METHODS)
            for avg in [values[j, g, m, :, slot, :].mean(0)]
        ),
    )
    total = sum(v[5] for v in elapsed)
    calls = sum(v[4] for v in elapsed)
    write(
        out / "run.json",
        dict(
            mode=manifest["mode"],
            id=manifest["id"],
            training_runs=RUNS, training_rounds=ROUNDS, paired_orders=PAIRS,
            bootstrap_units="matched order pair and map group",
            maps=ids.size,
            steps=STEPS,
            search_seconds=total,
            evaluation_seconds=sum(v[6] for v in elapsed),
            single_map_calls=calls,
            calls_per_second=calls / total,
            peak_GPU_allocated_bytes=max(v[7] for v in elapsed),
            bootstrap=10000 if (full or sub) else 0,
        ),
    )
    print(
        f"已汇总 {ids.size} 张地图，缓存记录的搜索耗时  {total:.2f} 秒，{calls/total:.1f} 次单图前向/秒。输出 {out}",
        flush=True,
    )


from functools import lru_cache


@lru_cache(None)
def prior_ids():
    with (SRC / "map_ids.csv").open() as f:
        return {
            int(r["public_index_0_based"])
            for r in csv.DictReader(f)
            if r["prior_record"] != "no_known_use"
        }
