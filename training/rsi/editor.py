"""单次决策依次使用诊断、试验、复测，锁定后不能改选。"""

import itertools
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .insertion import EPS, NAMES, diagnose, ranked_directions, solve, zero
from .memory import CAP, Record, State, describe, feedback, initial, pick, score

H = initial().w
ROLES = list(itertools.permutations(range(4)))


def direction(e):
    return e.feature * 2 + int(e.sign > 0)


def name(e):
    return NAMES[e.feature] + ("+" if e.sign > 0 else "-")


def asw(e):
    return tuple(e.child.tolist())


class Engine:
    def __init__(self, data):
        self.data = data
        # Cache only physical measurements. Never cache choices across histories.
        self.out = lru_cache(None)(self.out)
        self.diag = lru_cache(None)(self.diag)
        self.prepare = lru_cache(None)(self.prepare)
        self.describe = lru_cache(None)(self.describe)

    def cases(self, g, s):
        return [self.data[4 * g + i, s] for i in range(4)]

    def out(self, g, s, w):
        trials = [solve(c, np.array(w)) for c in self.cases(g, s)]
        assert all(z[0] >= 0 for z in trials)
        return np.array([z[0] for z in trials]), [set(z[2]) for z in trials]

    def diag(self, g, a, w):
        return diagnose(self.cases(g, a), np.array(w))

    def prepare(self, g, a, w, memory, strong):
        errors = self.diag(g, a, w)
        pool = ranked_directions(np.array(w), np.array(memory), errors)[:2]
        if strong and pool:
            assert w == H
            pool[0] = replace(pool[0], child=np.clip(2 * pool[0].child, -1, 1))
        fixed = ranked_directions(np.array(w), zero()[1], errors)
        ref = (
            next((e for e in fixed if e.feature != pool[0].feature), None)
            if len(pool) > 1
            else None
        )
        if ref is not None:
            assert ref.feature != pool[0].feature
        return pool, ref

    def describe(self, g, a, b, w, mem, strong):
        edits, ref = self.prepare(g, a, w, mem, strong)
        parent, ids = self.out(g, b, w)
        obs = []
        for e in edits:
            val, ix = self.out(g, b, asw(e))
            d = val - parent
            x = describe(
                e,
                np.array(w),
                self.diag(g, a, w),
                d,
                np.array([len(i - j) for i, j in zip(ix, ids)]),
            )
            obs.append((x, float(d.mean()), d.tolist()))
        return edits, ref, obs

    def lock(self, g, a, b, st, arm):
        edits, ref, obs = self.describe(g, a, b, st.w, st.memory, arm == "F")
        scores = [score(x, v, st.records) for x, v, _ in obs]
        picks = pick(scores, [x[0] for x in obs], st.votes)
        key = "original" if arm in ("A", "F") else "adaptive"
        rule = "context" if key == "adaptive" and st.votes >= 0 else "original"
        forced = max(range(len(obs)), key=lambda j: scores[j][rule]) if obs else -1
        return edits, ref, obs, picks, picks[key], forced

    def observe(self, g, c, w, locked):
        edits, ref, obs, picks, j, forced = locked
        parent = self.out(g, c, w)[0]
        cand = [self.out(g, c, asw(e))[0] for e in edits]
        x, y = (cand + [parent, parent])[:2]
        z = self.out(g, c, asw(ref))[0] if ref else parent
        return parent, x, y, z


def learn(st, arm, g, locked, arr, memory_scale=0.05):
    edits, _, obs, picks, j, _ = locked
    vals = [float((t - arr[0]).mean()) for t in arr[1 : 1 + len(edits)]]
    child = asw(edits[j]) if j >= 0 and vals[j] > EPS else st.w
    visited = st.visited + (g,)
    if arm == "A":
        return replace(st, w=child, visited=visited)
    assert arm == "B"
    memory = np.array(st.memory).reshape(-1)
    for edit, value in zip(edits, vals):
        k = direction(edit)
        memory[k] = np.clip(memory[k] + np.clip(value / memory_scale, -1, 1), -2, 2)
    rec = tuple(Record(g, x, v) for (x, _, _), v in zip(obs, vals))
    return State(
        child,
        tuple(map(tuple, memory.reshape(4, 2).tolist())),
        st.records + rec,
        st.votes + feedback(vals, picks),
        visited,
    )
