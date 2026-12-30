"""Evaluation starts from H0. A nomination precedes both held-out streams."""

from dataclasses import replace
import numpy as np
from .editor import H, ROLES, asw, name, direction
from .insertion import EPS, ranked_directions
from .memory import CAP, describe


def assess(engine, g, state, arm):
    st = replace(state, w=H)
    for k in range(0, 24, 2):
        a, b = ROLES[k][:2]
        edits, _, obs, picks, j, _ = engine.lock(
            g, a, b, st, "A" if arm == "no_history" else "B"
        )
        for _, _, c, d in ROLES[k : k + 2]:
            val = [
                float((engine.out(g, c, asw(e))[0] - engine.out(g, c, H)[0]).mean())
                for e in edits
            ]
            y = val[j] if j >= 0 else 0.0
            w = asw(edits[j]) if y > EPS else H
            gain = engine.out(g, d, w)[0]
            z = float((gain - engine.out(g, d, H)[0]).mean())
            lengths = [case.base for case in engine.cases(g, d)]
            final = float(np.mean(np.array(lengths) * (1 - gain / 100)))
            metrics = (
                y,
                z,
                float(gain.mean()),
                int(bool(edits)),
                int(j >= 0),
                int(y > EPS),
                int(z > EPS),
                final,
            )
            detail = (
                a,
                b,
                c,
                d,
                len(engine.diag(g, a, H)),
                len(edits),
                j,
                picks["original"],
                picks["context"],
                *[name(e) for e in edits],
                *[""] * (2 - len(edits)),
                *val,
                *[""] * (2 - len(val)),
                *w,
            )
            yield metrics, detail


def vec(x):
    return [*(v / 2 for v in x.parent), x.step, x.missed, x.changed, x.balance / 2]


class Monitor:
    def __init__(self, eng, group_count=16):
        # group_count groups x 12 diagnostic/screening pairs. Two c/d permutations per pair.
        size = group_count * 12
        self.eng = eng
        self.a = np.zeros((size, 4))
        self.ids = np.zeros((size, 4), dtype=int)
        self.x = np.zeros((size, 4, 8))
        self.b = np.zeros((size, 4))
        self.names = np.full((size, 4), "", dtype="U24")
        self.outcomes = np.zeros((size, 4, 2))
        for g in range(group_count):
            for k, (a, b, c, d) in enumerate(ROLES[::2]):
                assert ROLES[k * 2 + 1] == (a, b, d, c)
                i = g * 12 + k
                errors = eng.diag(g, a, H)
                edits = ranked_directions(np.asarray(H), np.zeros((4, 2)), errors)
                for e in edits:
                    j = e.feature
                    self.a[i, j] = abs(e.evidence)
                    self.ids[i, j] = direction(e)
                    parent, old = eng.out(g, b, H)
                    v, ix = eng.out(g, b, asw(e))
                    delta = v - parent
                    x = describe(
                        e,
                        np.array(H),
                        errors,
                        delta,
                        np.array([len(q - p) for q, p in zip(ix, old)]),
                    )
                    self.x[i, j] = vec(x)
                    self.names[i, j] = x.direction
                    self.b[i, j] = float(delta.mean())
                    for m, stream in enumerate([c, d]):
                        self.outcomes[i, j, m] = float(
                            (
                                eng.out(g, stream, asw(e))[0] - eng.out(g, stream, H)[0]
                            ).mean()
                        )
        self.row = np.arange(size)

    def choices(self, st):
        priority = self.a * np.exp(np.ravel(st.memory)[self.ids])
        ids = np.argsort(-priority, axis=1, kind="stable")[:, :2]
        valid = np.take_along_axis(priority, ids, axis=1) > 0
        loc = (self.row[:, None], ids)
        x, names = self.x[loc], self.names[loc]
        num = np.zeros_like(valid, dtype=float)
        den = num.copy()
        for rec in st.records:
            h = rec.situation
            weight = (h.direction == names) * np.maximum(
                0.0, 1 - np.abs(x - vec(h)).max(axis=2)
            )
            num += weight * max(-CAP, min(CAP, rec.outcome))
            den += weight
        raw = self.b[loc]
        context = (raw + num) / (1 + den)

        def pick(scores):
            v = np.where(valid, scores, -np.inf)
            ix = v.argmax(1)
            return np.where(v[self.row, ix] > EPS, ids[self.row, ix], -1)

        hist = pick(context)
        return (hist if st.votes >= 0 else pick(raw)), hist, np.where(valid, ids, -1)

    def measure(self, j, pool):
        # Features uniquely identify directions for this a at H0.
        vals = self.outcomes[self.row, j, :] * (j >= 0)[:, None]
        proposed = np.broadcast_to((j >= 0)[:, None], vals.shape)
        accept = vals > EPS
        z = vals[:, ::-1] * accept
        available = (
            (self.outcomes[self.row[:, None], pool, :] > EPS) & (pool[:, :, None] >= 0)
        ).any(1)
        m = np.stack(
            [
                vals,
                z,
                proposed,
                accept,
                z > EPS,
                z < -EPS,
                available & ~proposed,
                available & proposed & ~accept,
                available,
            ],
            axis=-1,
        ).reshape(len(self.row) // 12, 24, -1)
        return m.mean(1), z.reshape(len(self.row) // 12, 24)


def subset(db, groups):
    ids = np.asarray(list(groups))
    assert len(set(ids)) == len(ids)
    loc = (ids[:, None] * 12 + np.arange(12)).ravel()
    m = Monitor.__new__(Monitor)
    m.row = np.arange(len(loc))
    for k in db:
        setattr(m, k, db[k][loc])
    return m


def measure(m, st):
    _, hist, ids = m.choices(st)
    return m.measure(hist, ids)[0][:, 1]
