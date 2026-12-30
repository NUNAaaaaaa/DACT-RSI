"""Official inputs, content checks, write-to-temp-then-replace persistence."""

from pathlib import Path
import io, json, hashlib, os, pickle, csv, tempfile, contextlib
import numpy as np
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "inputs"
STEPS = (100, 500, 1000)
PAIRS = 8
RUNS = 2 * PAIRS
ROUNDS = 32
PIN = "6b489804d5f2cf1bd63d8e69b007ccba61f9db15bf06d965f52939a42422c815"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def must(ok, msg):
    if not ok:
        raise ValueError(msg)


def serial(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False)


def file_id(p):
    return sha(p.read_bytes())


def fingerprint(paths):
    return sha(
        serial({f.relative_to(ROOT).as_posix(): file_id(f) for f in paths}).encode()
    )


def search_id():
    return fingerprint(
        [
            ROOT / "search.py",
            ROOT / "rsi/solver.py",
            *(ROOT / "rsi/network").glob("*.py"),
        ]
    )


def score_id():
    return fingerprint(
        [
            ROOT / "scoring.py",
            *[
                ROOT / ("rsi/" + n + ".py")
                for n in ("editor", "memory", "insertion", "evaluate")
            ],
        ]
    )


MAP_SEED = 171720261229
SEARCH_SEED = 171720260000
COORD_SHA = "e239fc4a4afa59413566270cda64d139086bddc40339e97639a37e01ec8a2996"

@lru_cache(None)
def verify_inputs():
    index = ROOT / "inputs.json"
    must(file_id(index) == PIN, "P17F input manifest checksum mismatch")
    for name, value in json.loads(index.read_text()).items():
        must(file_id(ROOT / name) == value, "Input checksum mismatch: " + name)

@lru_cache(None)
def read_inputs():
    verify_inputs()
    xy = np.ascontiguousarray(np.random.Generator(np.random.PCG64(MAP_SEED)).random(
        (10000, 100, 2), dtype=np.float64), dtype="<f8")
    must(sha(xy.tobytes(order="C")) == COORD_SHA, "P17F coordinate checksum mismatch")
    ids = np.arange(10000, dtype=np.int32).reshape(2500,4)
    xy.flags.writeable = False
    ids.flags.writeable = False
    return xy, ids

@lru_cache(None)
def read_calibration():
    verify_inputs()
    xy = np.load(SRC / "calibration.npy", allow_pickle=False)
    must(xy.shape == (256, 100, 2), "Invalid old calibration set")
    return xy, np.arange(256, dtype=np.int32).reshape(64,4)


@contextlib.contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, prefix=".tmp-"
    ) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        with tmp.open("rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write(path, data):
    with atomic(path) as tmp:
        tmp.write_text(serial(data) + "\n", encoding="utf-8")


def save(path, key, **items):
    values = {k: np.asarray(v) for k, v in items.items()}
    values["key"] = np.array(key)
    with atomic(path) as tmp, tmp.open("wb") as f:
        np.savez(f, **values)


def read(path, key):
    with np.load(path, allow_pickle=False) as f:
        r = dict(f)
    must(str(r.pop("key")) == key, "缓存来自不同配置或批次 " + str(path))
    return r


@contextlib.contextmanager
def exclusive(folder):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / ".lock").open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as err:
            raise RuntimeError("已有进程在使用该输出目录") from err
        yield


def chunks(n, size):
    must(size > 0, "批量必须为正")
    return [(i, min(i + size, n)) for i in range(0, n, size)]


def validate(data, ids, xy):
    b = len(ids) * 16
    must(np.array_equal(data["ids"], ids), "缓存编号与清单不同")
    for step in STEPS:
        tour, hist, dist = (data[f"{k}{step}"] for k in ("best", "history", "length"))
        must(
            tour.shape == (b, 100)
            and hist.shape == (40, b, 100)
            and dist.shape == (b,),
            "轨迹尺寸错误",
        )
        for item in (tour, hist):
            must(
                np.array_equal(
                    np.sort(item, axis=-1), np.broadcast_to(np.arange(100), item.shape)
                ),
                "城市排列错误",
            )
        coords = xy[np.repeat(ids.ravel(), 4)]
        pts = coords[np.arange(b)[:, None], tour]
        exact = np.linalg.norm(pts - np.roll(pts, -1, axis=1), axis=2).sum(1)
        must(np.max(np.abs(exact - dist)) < 1e-5, "路长核验失败")
        if step != 100:
            must((dist <= last).all(), "最短路线记录异常")
        last = dist
