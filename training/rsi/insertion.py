"""Restricted, rule-level editing of a read-only TSP100 observer. NumPy only."""

from dataclasses import dataclass

import numpy as np

NAMES = ("alternative", "incident", "asymmetry", "unstable")
N = 100
K = 10
EPS = 1e-9


def zero():
    return np.zeros(4), np.zeros((4, 2))


def length(d, t):
    return float(d[t, np.roll(t, -1)].sum())


def rank(x):
    # Midranks in [0,1], including ties.
    return ((x[:, None] > x).sum(1) + 0.5 * ((x[:, None] == x).sum(1) - 1)) / 99


@dataclass
class Case:
    mid: int
    draw: int
    tour: np.ndarray
    d: np.ndarray
    base: float
    detour: np.ndarray
    x: np.ndarray


def make_case(mid, draw, coords, tour, history):
    assert np.array_equal(np.sort(tour), np.arange(100))
    d = np.linalg.norm(coords[:, None] - coords[None, :], axis=2)
    cost = length(d, tour)
    left, right = np.roll(tour, 1), np.roll(tour, -1)
    a, b = d[tour, left], d[tour, right]
    detour = a + b - d[left, right]
    other = d[tour].copy()
    for ids in (left, right, tour):
        other[np.arange(N), ids] = np.inf
    counts = np.zeros((N, N), int)
    for t in history[-40:]:
        for side in (-1, 1):
            counts[t, np.roll(t, side)] += 1
    missed = 80 - counts[tour, left] - counts[tour, right]
    x = np.stack(
        [rank(other.min(1)), rank(a + b), rank(abs(a - b)), rank(missed)], axis=1
    )
    return Case(mid, draw, tour, d, cost, detour / (cost / N), x)


def score(c, w):
    return c.detour + c.x @ w


def select(c, w):
    return np.argsort(-score(c, w), kind="stable")[:K]


def audit_nodes(c, positions):
    """Examine exactly 98 possible insertions for each selected city."""
    t, d = c.tour, c.d
    i = np.asarray(positions, dtype=int)
    assert len(i) == len(np.unique(i)) and np.all((0 <= i) & (i < N))
    edges = np.arange(N)[None, :]
    j = np.where((edges != i[:, None]) & (edges != (i[:, None] - 1) % N))[1].reshape(
        len(i), 98
    )
    u, v = t[j], t[(j + 1) % N]
    a, b, z = t[i - 1], t[i], t[(i + 1) % N]
    gain = (d[a, b] + d[b, z] - d[a, z])[:, None] - (
        d[u, b[:, None]] + d[b[:, None], v] - d[u, v]
    )
    best_j = j[np.arange(len(i)), gain.argmax(1)]
    return gain.max(1), best_j


def solve(c, w):
    ids = select(c, w)
    gains, after = audit_nodes(c, ids)
    j = int(gains.argmax())
    i = int(ids[j])
    k = int(after[j])
    out = np.insert(np.delete(c.tour, i), k + 1 - int(i < k), c.tour[i])
    assert np.array_equal(np.sort(out), np.arange(N))
    cost = length(c.d, out)
    assert abs(c.base - cost - gains[j]) < EPS
    if cost >= c.base - EPS:
        return 0.0, c.tour.copy(), ids
    return 100 * (c.base - cost) / c.base, out, ids


@dataclass
class Edit:
    feature: int
    sign: int
    evidence: float
    priority: float
    child: np.ndarray


def diagnose(cases, w):
    """仅在诊断流全查，正常求解只检查十个城市。"""
    errors = []
    for c in cases:
        gain, _ = audit_nodes(c, np.arange(N))
        keep = select(c, w)
        a = int(gain.argmax())
        b = int(keep[-1])
        best = max(0.0, float(gain[a]))
        parent = max(0.0, float(gain[keep].max()))
        if best - parent <= EPS:
            continue
        s = score(c, w)
        errors.append(
            dict(
                mid=c.mid,
                draw=c.draw,
                missed=int(c.tour[a]),
                boundary=int(c.tour[b]),
                rank=int(np.where(np.argsort(-s, kind="stable") == a)[0][0] + 1),
                regret_pp=100 * (best - parent) / c.base,
                score_gap=float(s[b] - s[a]),
                diff=c.x[a] - c.x[b],
            )
        )
    return errors


def ranked_directions(w, memory, errors):
    """Construct public direction descriptors. No B or C outcomes are visible."""
    if not errors:
        return []
    diff = np.array([e["diff"] for e in errors])
    margins = np.array([e["score_gap"] for e in errors])
    loss = np.array([e["regret_pp"] for e in errors])
    signal = loss @ diff / loss.sum()
    choices = []
    for f, v in enumerate(signal):
        if abs(v) < 1e-12:
            continue
        s = 1 if v > 0 else -1
        agrees = s * diff[:, f] > 0
        distance = np.median(margins[agrees] / abs(diff[agrees, f]))
        child = w.copy()
        child[f] = np.clip(w[f] + s * np.clip(1.05 * distance, 0.05, 1.0), -1.0, 1.0)
        if child[f] == w[f]:
            continue
        priority = abs(v) * np.exp(memory[f, int(s > 0)])
        choices.append(Edit(f, s, float(v), float(priority), child))
    return sorted(choices, key=lambda z: (-z.priority, z.feature))
