"""The only online end conditions are target attainment and the round cap."""

from .evaluate import measure, subset


def decision(db, state, t, threshold):
    if t == 32:
        return "limit", None
    if threshold is not None and t in (16, 20, 24, 28):
        quality = float(measure(subset(db, range(256, 272)), state).mean())
        return ("target" if quality >= threshold else "continue"), quality
    return "continue", None
