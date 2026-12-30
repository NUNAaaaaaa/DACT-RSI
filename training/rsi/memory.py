"""按历史案例相似度评估提案。"""

import json
from dataclasses import asdict, dataclass

import numpy as np

from .insertion import EPS, NAMES, K, zero

CAP = 0.05  # pp, same unit used by the original proposal-memory update
MODES = ("original", "pooled", "fixed_extra", "bounded", "context", "adaptive")


@dataclass(frozen=True)
class Situation:
    direction: str
    parent: tuple
    step: float
    missed: float
    changed: float
    balance: float


@dataclass(frozen=True)
class Record:
    group: int
    situation: Situation
    outcome: float


@dataclass(frozen=True)
class State:
    w: tuple
    memory: tuple
    records: tuple = ()
    votes: int = 0
    visited: tuple = ()

    def save(self):
        return json.dumps(asdict(self), allow_nan=False, separators=(",", ":"))

    @staticmethod
    def restore(text):
        d = json.loads(text)
        history = []
        for r in d["records"]:
            x = r["situation"]
            x["parent"] = tuple(x["parent"])
            history.append(Record(r["group"], Situation(**x), r["outcome"]))
        return State(
            tuple(d["w"]),
            tuple(map(tuple, d["memory"])),
            tuple(history),
            d["votes"],
            tuple(d["visited"]),
        )


def initial():
    w, m = zero()
    return State(tuple(w.tolist()), tuple(map(tuple, m.tolist())))


def describe(edit, w, errors, b, changes):
    name = NAMES[edit.feature] + ("+" if edit.sign > 0 else "-")
    balance = (int(sum(b > EPS)) - int(sum(b < -EPS))) / len(b)
    return Situation(
        name,
        tuple(w.tolist()),
        float(abs(edit.child[edit.feature] - w[edit.feature])),
        len(errors) / len(b),
        float(np.mean(changes) / K),
        balance,
    )


def similarity(x, y):
    if x.direction != y.direction:
        return 0.0
    # A large mismatch on any one dimension limits the contribution of that record.
    distance = max(
        max(abs(a - b) / 2 for a, b in zip(x.parent, y.parent)),
        abs(x.step - y.step),
        abs(x.missed - y.missed),
        abs(x.changed - y.changed),
        abs(x.balance - y.balance) / 2,
    )
    return max(0.0, 1.0 - distance)


def score(x, b, records):
    refs = [r for r in records if r.situation.direction == x.direction]
    assert len({r.group for r in refs}) == len(refs)
    weights = [similarity(x, r.situation) for r in refs]
    raw = [r.outcome for r in refs]
    bounded = [max(-CAP, min(CAP, v)) for v in raw]
    return dict(
        original=b,
        pooled=(b + sum(raw)) / (1 + len(raw)),
        bounded=(b + sum(bounded)) / (1 + len(bounded)),
        context=(b + sum(v * s for v, s in zip(bounded, weights))) / (1 + sum(weights)),
        sources=[r.group for r in refs],
        historical_c=raw,
        weights=weights,
    )


def decide(scores, key):
    if not scores:
        return -1
    j = max(range(len(scores)), key=lambda j: scores[j][key])
    return j if scores[j][key] > EPS else -1


def pick(scores, situations, votes):
    choices = {
        key: decide(scores, key) for key in ("original", "pooled", "bounded", "context")
    }
    base = choices["original"]
    extra = next(
        (j for j, x in enumerate(situations) if x.direction == "alternative-"), -1
    )
    choices["fixed_extra"] = base if base >= 0 else extra
    choices["adaptive"] = choices["context"] if votes >= 0 else base
    return choices


def payoff(values, j):
    return float(values[j]) if j >= 0 else 0.0


def feedback(values, choices):
    # Both actions were locked before C was read. Do not cherry-pick the best C.
    diff = payoff(values, choices["context"]) - payoff(values, choices["original"])
    return int(diff > EPS) - int(diff < -EPS)
