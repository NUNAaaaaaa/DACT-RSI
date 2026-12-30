"""Timing only. All calibration uses previously registered groups. No outcome-based choices."""

import gc, time, statistics, platform
import numpy as np
from p17f_utils import log
from storage import read_calibration, must, SRC
import torch
from rsi.solver import Solver, State, advance
import fast_dact, search


def hardware(device):
    result = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=device,
        cuda=torch.version.cuda,
    )
    if device == "cuda":
        must(torch.cuda.is_available(), "CUDA 不可用，已停止。")
        prop = torch.cuda.get_device_properties(0)
        result.update(
            name=prop.name,
            total_mib=round(prop.total_memory / 2**20),
            capability=list(torch.cuda.get_device_capability(0)),
        )
    return result


@torch.inference_mode()
def trial(device, xy, ids, steps=64, loops=2, verify_steps=8):
    b = len(ids)
    search.setup(device, 1)
    x = torch.tensor(xy[np.repeat(ids.ravel(), 4)], dtype=torch.float32, device=device)
    base = Solver(SRC / "tsp100-epoch-195.pt", device)
    fast = fast_dact.make(device)
    gen = torch.Generator(device=device).manual_seed(171203)
    s = State.initial(x)
    z = State.initial(x)
    equal = True
    for _ in range(verify_steps):
        a = base.logits(s)
        y = fast.logits(z)
        if not torch.equal(a, y):
            equal = False
            break
        q = torch.multinomial(a.softmax(1), 1, generator=gen).squeeze(1)
        pair = torch.stack([q // 100, q % 100], 1)
        advance(s, pair)
        fast_dact.move(z, pair)
        if not all(
            torch.equal(getattr(s, k), getattr(z, k))
            for k in ("tour", "best", "length", "stall", "last")
        ):
            equal = False
            break
        s.reset(s.stall >= 250)
        z.reset(z.stall >= 250)
    rows = []
    for cached, actor, move in [(False, base, advance), (True, fast, fast_dact.move)]:
        if cached and not equal:
            continue
        elapsed = []
        for i in range(loops):
            snap = State.initial(x)
            rng = torch.Generator(device=device).manual_seed(171203 + i)
            search.sync(actor.device)
            start = time.perf_counter()
            for _ in range(steps):
                p = actor.logits(snap).softmax(1)
                q = torch.multinomial(p, 1, generator=rng).squeeze(1)
                move(snap, torch.stack([q // 100, q % 100], 1))
                snap.reset(snap.stall >= 250)
            search.sync(actor.device)
            elapsed.append(time.perf_counter() - start)
        rate = 16 * b * steps / statistics.mean(elapsed)
        peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0
        rows.append(
            dict(
                batch=b,
                cached=cached,
                check=equal,
                seconds=elapsed,
                rate=rate,
                peak_mib=peak,
            )
        )
        tag = "复用第一层" if cached else "原版"
        log(
            f"测速每批 {b} 组，{tag}，{rate:,.0f} 次单图前向/秒，峰值分配 {peak:.0f} MiB"
        )
    if not equal:
        log("该形状的优化实现与原版有差异，此次仅选原版。")
    return rows


def tune():
    env = hardware("cuda")
    xy, groups = read_calibration()
    log(
        f"设备 {env['name']}，总显存 {env['total_mib']} MiB，PyTorch {env['torch']}，CUDA {env['cuda']}"
    )
    rows = []
    # 2,500 groups has a last batch of four for all larger powers of two.
    for b in (4, 8, 16, 32, 64):
        gc.collect()
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0] / 2**20
        if rows and 2 * max(r["peak_mib"] * b / r["batch"] for r in rows) > free:
            log(f"空闲显存 {free:.0f} MiB，停止增加批量。")
            break
        try:
            rows.extend(trial("cuda", xy, groups[:b]))
        except torch.cuda.OutOfMemoryError:
            log(f"每批 {b} 组显存不足，停止增加批量。")
            break
    gc.collect()
    torch.cuda.empty_cache()
    must(rows, "测速显存不足，请检查是否有其他 GPU 任务。")
    winner = max(
        (r for r in rows if not r["cached"] or all(t["check"] for t in rows)),
        key=lambda r: r["rate"],
    )
    log(
        f"选择每批 {winner['batch']} 组，复用第一层计算 {winner['cached']}。纯搜索粗估 {40000000 / winner['rate'] / 60:.1f} 分钟，实际进度以正式运行日志为准。"
    )
    return dict(
        hardware=env,
        chosen=winner,
        tests=rows,
        steps_per_trial=64,
        repeats=2,
        verification_steps=8,
    )
