"""One DACT rollout per route, checkpointing RNG and complete solver state."""

from collections import deque
from time import perf_counter
import numpy as np
import torch
from rsi.solver import Solver, State, advance
from storage import STEPS, SRC, save, read, must, validate


def setup(device, threads):
    torch.set_num_threads(threads)
    if device == "cuda":
        must(torch.cuda.is_available(), "CUDA 不可用")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()


def solver(device):
    return Solver(SRC / "tsp100-epoch-195.pt", device)


def sync(d):
    if d.type == "cuda":
        torch.cuda.synchronize(d)


def cpu(a):
    return a.detach().cpu().numpy().copy()


@torch.inference_mode()
def rollout(model, xy, ids, seed, folder, key, pause=0, interval=100):
    # Flatten in the order [group, map, independent route]. Never take min across routes here.
    d = model.device
    sync(d)
    start = perf_counter()
    x = torch.tensor(xy[np.repeat(ids.ravel(), 4)], dtype=torch.float32, device=d)
    gen = torch.Generator(device=d).manual_seed(seed)
    partial = folder / "progress.npz"
    fields = ("tour", "best", "length", "stall", "last")
    prior = 0.0
    pos = 0
    history = deque(maxlen=40)
    snap = {}
    if partial.exists():
        r = read(partial, key)
        must(np.array_equal(ids, r["ids"]), "断点编号有误")
        pos = int(r["step"])
        prior = float(r["seconds"])
        must(0 < pos < 1000 and len(r["recent"]) == min(pos, 40), "断点步数错误")
        st = State(x, *(torch.from_numpy(r[f]).to(d) for f in fields))
        gen.set_state(torch.from_numpy(r["rng"]))
        history.extend(torch.from_numpy(r["recent"]).to(d).unbind())
        snap = {
            k: r[k]
            for n in STEPS
            if n <= pos
            for k in (f"best{n}", f"length{n}", f"history{n}")
        }
        print(f"从第 {pos} 步恢复，下一步 {pos+1}", flush=True)
    else:
        st = State.initial(x)
    for t in range(pos + 1, 1001):
        probs = model.logits(st).softmax(1)
        a = torch.multinomial(probs, 1, generator=gen).squeeze(1)
        advance(st, torch.stack([a // 100, a % 100], 1))
        history.append(st.tour.to(torch.uint8))
        st.reset(st.stall >= 250)
        if t in STEPS:
            snap[f"best{t}"] = cpu(st.best.byte())
            snap[f"length{t}"] = cpu(st.length)
            snap[f"history{t}"] = cpu(torch.stack(list(history)))
        if t < 1000 and (t % interval == 0 or t == pause):
            sync(d)
            sec = prior + perf_counter() - start
            save(
                partial,
                key,
                ids=ids,
                step=t,
                rng=cpu(gen.get_state()),
                seconds=sec,
                recent=cpu(torch.stack(list(history))),
                **{k: cpu(getattr(st, k)) for k in fields},
                **snap,
            )
            if t in (100, 500, 900):
                print(f"已保存第 {t} 步断点", flush=True)
            if t == pause:
                return False
    sync(d)
    seconds = prior + perf_counter() - start
    snap.update(
        ids=ids,
        seconds=seconds,
        seed=seed,
        peak_bytes=torch.cuda.max_memory_allocated(d) if d.type == "cuda" else 0,
    )
    validate(snap, ids, xy)
    save(folder / "routes.npz", key, **snap)
    partial.unlink(missing_ok=True)
    print(
        f"搜索完成，{len(x)} 条路线共 {len(x)*1000:,} 次单图前向计算，{seconds:.2f} 秒",
        flush=True,
    )
    return True
