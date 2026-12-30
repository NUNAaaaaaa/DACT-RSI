"""Frozen seed derivation, map construction and case loading."""

import numpy as np
from .editor import Engine
from .insertion import make_case


def draws(seed, split, index):
    return (
        np.random.SeedSequence(
            [seed, {"train": 1, "monitor": 2, "test": 3}[split], index]
        )
        .generate_state(5, dtype=np.uint64)
        .tolist()
    )


def maps(seed):
    rng = np.random.default_rng(seed)
    x = rng.random((4, 100, 2))
    for i in (2, 3):
        centers = rng.uniform(0.14, 0.86, (5, 2))
        z = np.repeat(centers, 20, axis=0) + rng.normal(0, 0.055, (100, 2))
        rng.shuffle(z)
        x[i] = 1 - np.abs(1 - np.mod(z, 2))
    return x


def validate(z, steps, seeds):
    assert np.array_equal(z["seeds"], np.array(seeds, dtype=np.uint64))
    assert np.array_equal(z["budgets"], steps)
    x = z["coords"]
    assert np.array_equal(x, maps(seeds[0]))
    assert z["tour"].shape == (len(steps), 4, 4, 100)
    assert z["history"].shape == (len(steps), 4, 40, 4, 100)
    for key in ["tour", "history"]:
        assert (np.sort(z[key], axis=-1) == np.arange(100)).all()
    xy = x[np.arange(4)[:, None], z["tour"]]
    length = np.linalg.norm(xy - np.roll(xy, 1, axis=-2), axis=-1).sum(-1)
    np.testing.assert_allclose(length, z["length"], rtol=0, atol=1e-5)
    assert (np.diff(z["length"], axis=0) <= 0).all()


def load_engine(cfg, cache, split, ids, j):
    data = {}
    for g in ids:
        file = cache / split / f"{g:05}.npz"
        if not file.exists():
            raise FileNotFoundError(f"{file} 缺失，请先运行 generate")
        with np.load(file, allow_pickle=False) as f:
            z = dict(f)
        validate(z, cfg["budgets"], draws(cfg["seed"], split, g))
        for s in range(4):
            for i in range(4):
                mid = 4 * g + i
                data[mid, s] = make_case(
                    mid,
                    s,
                    z["coords"][i],
                    z["tour"][j, s, i],
                    z["history"][j, s, :, i].astype(int),
                )
    return Engine(data)
