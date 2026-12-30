"""Replay the frozen RSI states. No learning, state selection or tuning on these maps."""

from dataclasses import replace
from functools import lru_cache
import csv, gzip, json, math, time
import numpy as np
from rsi.insertion import make_case, EPS
from rsi.editor import H, Engine, ROLES
from rsi.evaluate import assess, Monitor
from rsi.memory import State, initial
from storage import SRC, must, STEPS, RUNS, ROUNDS

METHODS = (
    "DACT_first",
    "DACT_matched",
    "DACT_best4",
    "H0",
    "RSI",
    "no_history",
    "fixed",
)
DETAIL = (
    "a",
    "b",
    "c",
    "d",
    "omitted",
    "candidates",
    "selection",
    "pick_B",
    "pick_Q",
    "edit0",
    "edit1",
    "Y0",
    "Y1",
    "w0",
    "w1",
    "w2",
    "w3",
)
METRIC = ("Y", "Z", "G", "generated", "chosen", "accepted", "positive", "length")


@lru_cache(None)
def states(n):
    must(n in STEPS, "没有对应训练结果")
    out = {}
    for i in range(RUNS):
        root = SRC / "traces"
        with gzip.open(root / f"trace_{n}_{i}.json.gz") as f:
            items = json.load(f)["states"]
        with (root / f"paths_{n}_{i}.csv").open(encoding="utf-8-sig") as f:
            for item, row in zip(items, csv.DictReader(f), strict=True):
                must(
                    int(row["steps"]) == n
                    and int(row["seed"]) == i
                    and all(item[k] == row[k] for k in ("arm", "policy", "mask")),
                    "状态与训练记录不同",
                )
        for arm in ("R", "F"):
            gate, full, *others = [q for q in items if q["arm"] == arm]
            k = gate["mask"].count("1")
            must(
                gate["policy"] == "gate"
                and full["policy"] == "all"
                and full["mask"] == "m" + "1" * (ROUNDS // 4)
                and all(len(q["mask"]) == ROUNDS // 4 + 1 and q["mask"].startswith("m")
                        and set(q["mask"][1:]) <= {"0", "1"} for q in (gate, full, *others))
                and len(others) == math.comb(ROUNDS // 4, k)
                and len({q["mask"] for q in others}) == len(others)
                and all(
                    q["policy"] == "random" and q["mask"].count("1") == k
                    for q in others
                ),
                "保留更新的次数不匹配",
            )
            must(
                any(
                    q["mask"] == gate["mask"] and q["state"] == gate["state"]
                    for q in others
                ),
                "找不到对应状态",
            )
            for policy, records in [
                ("gate", [gate]),
                ("random", others),
                ("all", [full]),
            ]:
                out[arm, policy, i] = tuple(
                    replace(State.restore(q["state"]), votes=0, w=H) for q in records
                )
    return out


def engine_for(data, xy, n):
    ids = data["ids"]
    tour = data[f"best{n}"].reshape(-1, 4, 100).astype(int)
    hist = data[f"history{n}"].reshape(40, -1, 4, 100).astype(int)
    return Engine(
        {
            (m, s): make_case(m, s, xy[i], tour[m, s], hist[:, m, s])
            for m, i in enumerate(ids.ravel())
            for s in range(4)
        }
    )


def evaluate(eng, g, n, writer=None, group_id=None):
    # out[method, training run, map, (length, % shortened relative to DACT)]
    base = np.array([[c.base for c in eng.cases(g, d)] for d in range(4)])
    gains = np.array([eng.out(g, d, H)[0] for d in range(4)])
    lengths = base * (1 - gains / 100)
    result = np.zeros((len(METHODS), RUNS, 4, 2))
    result[0, :, :, 0] = base[0]
    result[1, :, :, 0] = base.mean(0)
    result[2, :, :, 0] = base.min(0)
    result[2, :, :, 1] = (100 * (1 - base.min(0) / base)).mean(0)
    result[3, :, :, 0] = lengths.mean(0)
    result[3, :, :, 1] = gains.mean(0)
    times = []
    frozen = states(n)
    for method, arm in [("RSI", "R"), ("no_history", None), ("fixed", "F")]:
        start = time.perf_counter()
        idx = METHODS.index(method)
        for i in range(RUNS if arm else 1):
            st = frozen[arm, "gate", i][0] if arm else initial()
            seen = []
            for metrics, detail in assess(
                eng, g, st, "recursive" if arm else "no_history"
            ):
                a, b, c, d = detail[:4]
                seen.append((a, b, c, d))
                trial = eng.out(g, d, tuple(detail[-4:]))[0]
                final = base[d] * (1 - trial / 100)
                must(
                    abs(final.mean() - metrics[7]) < 1e-10
                    and abs((trial - gains[d]).mean() - metrics[1]) < 1e-10,
                    "逐图结果不一致",
                )
                result[idx, i, :, 0] += final / 24
                result[idx, i, :, 1] += trial / 24
                if writer is not None:
                    writer.writerow(
                        [
                            n,
                            group_id,
                            method,
                            i if arm else -1,
                            *detail,
                            *metrics,
                            *final,
                            *trial,
                        ]
                    )
            must(seen == ROLES, "路线分工不完整")
        if not arm:
            result[idx, 1:] = result[idx, 0]
        times.append(time.perf_counter() - start)
    must(np.isfinite(result).all() and (result[:, :, :, 0] > 0).all(), "分数无效")
    return result, times


def selection_comparison(eng, n, count, main):
    # Extra comparison for P17-E, from the same routes. Average scores, never states.
    monitor = Monitor(eng, group_count=count)
    out = {}
    for arm, method in [("R", "RSI"), ("F", "fixed")]:
        for policy in ("gate", "random", "all"):
            by_run = []
            for i in range(RUNS):
                scores = []
                for st in states(n)[arm, policy, i]:
                    _, j, pool = monitor.choices(st)
                    scores.append(monitor.measure(j, pool)[0][:, 1])
                by_run.append(np.mean(scores, axis=0))
            matrix = np.array(by_run)
            if policy == "gate":
                np.testing.assert_allclose(
                    matrix,
                    (main[:, METHODS.index(method), :, :, 1] - main[:, 3, :, :, 1])
                    .mean(-1)
                    .T,
                    rtol=0,
                    atol=1e-10,
                )
            out[f"{arm}_{policy}"] = matrix
    return out
