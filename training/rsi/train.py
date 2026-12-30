"""One chain. No test groups or reference states are arguments to training."""

import json
from dataclasses import replace
import numpy as np
from .editor import learn, name, Engine
from .memory import initial, score
from .dataset import load_engine
from .evaluate import subset, measure
from .stopping import decision


def schedule(seed, chain, cohort):
    if cohort == "standard":
        groups = [8 * i + chain for i in range(32)]
        valid = (
            np.random.default_rng([seed, chain, 808])
            .permutation([i for i in range(256) if i % 4 != chain % 4])
            .tolist()[:64]
        )
        roles = [
            np.random.default_rng([seed, chain, t, 111]).permutation(4).tolist()
            for t in range(1, 33)
        ]
    else:
        rng = np.random.default_rng([seed, chain])
        order = rng.permutation(256).tolist()
        groups, valid = order[:32], order[32:96]
        roles = [rng.permutation(4).tolist() for _ in range(32)]
    assert len(set(groups + valid)) == 96
    return dict(groups=groups, valid=valid, roles=roles)


def step(eng, st, g, roles, fixed):
    a, b, c, _ = roles
    assert g not in st.visited
    source = replace(st, memory=initial().memory) if fixed else st
    lock = eng.lock(g, a, b, source, "A" if fixed else "B")
    edits, _, obs, picks, j, _ = lock
    key = "original" if fixed or st.votes < 0 else "context"
    candidates = []
    for e, (s, v, _) in zip(edits, obs, strict=True):
        q = score(s, v, st.records)
        candidates.append(
            dict(
                name=name(e),
                raw=v,
                context=q["context"],
                used=q[key],
                similarity=q["weights"],
                history=q["historical_c"],
                proposed=e.child.tolist(),
            )
        )
    arr = eng.observe(g, c, st.w, lock)
    nxt = learn(st, "B", g, lock, arr, memory_scale=0.05)
    updates = [r.outcome for r in nxt.records[len(st.records) :]]
    for x, value in zip(candidates, updates, strict=True):
        x["validation"] = value
    event = dict(
        group=g,
        roles="".join(map(str, roles)),
        pool="|".join(map(name, edits)),
        selected=name(edits[j]) if j >= 0 else "",
        adopt=int(nxt.w != st.w),
        vote_before=st.votes,
        vote_after=nxt.votes,
        record_count=len(nxt.records),
        parent=json.dumps(st.w),
        updates=json.dumps(updates),
    )
    detail = dict(
        rule=key,
        candidates=candidates,
        child=nxt.w,
        memory=nxt.memory,
        validation=updates[j] if j >= 0 else None,
    )
    return nxt, event, detail


class Dataset:
    def __init__(self, inputs, steps):
        cfg = json.loads((inputs / "ref/manifest.json").read_bytes())["config"]
        assert cfg["seed"] == 271226 and cfg["budgets"] == [100, 500, 1000]
        self.steps = steps
        self.load = lambda ids: load_engine(
            cfg, inputs / "c", "train", ids, cfg["budgets"].index(steps)
        ).data
        with np.load(inputs / f"p8/probes_{steps}.npz") as z:
            self.db = dict(z)
        self.data = None

    def preload(self):
        self.data = self.load(range(256))


def run(ds, config, chain, mode="standard", fixed=False):
    cohort = "standard" if mode == "standard" else "target"
    assert mode in ("standard", "target", "full") and (not fixed or mode == "standard")
    assert 0 <= chain < (8 if cohort == "standard" else 32)
    seed = (
        config["standard"]["frozen"]["training_root"]
        if cohort == "standard"
        else config["target"]["new_schedule_seed"]
    )
    threshold = (
        config["thresholds"]["thresholds"][str(ds.steps)] if mode == "target" else None
    )
    plan = schedule(seed, chain, cohort)
    eng = Engine(ds.data if ds.data is not None else ds.load(plan["groups"]))
    st = initial()
    gates, events, states, details = [], [], [], []
    for i in range(8):
        old = st
        for t in range(4 * i, 4 * i + 4):
            st, ev, detail = step(eng, st, plan["groups"][t], plan["roles"][t], fixed)
            events.append(ev)
            details.append(dict(round=t + 1, **ev, **detail))
        panel = subset(ds.db, plan["valid"][8 * i : 8 * i + 8])
        votes = measure(panel, st) - measure(panel, old)
        delta = float(votes.mean())
        take = delta > 1e-12
        if not take:
            st = old
        reason, quality = decision(ds.db, st, len(events), threshold)
        gates.append(
            dict(
                round=len(events),
                votes=votes.tolist(),
                delta=delta,
                take=take,
                quality=quality,
            )
        )
        states.append(st.save())
        if reason != "continue":
            break
    return dict(
        mode=mode,
        steps=ds.steps,
        chain=chain,
        arm="F" if fixed else "R",
        threshold=threshold,
        reason=reason,
        rounds=len(events),
        plan=plan,
        gates=gates,
        states=states,
        events=events,
        details=details,
    )
