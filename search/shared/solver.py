"""Frozen TSP100 actor, successor-compatible vectorized moves and matched rollouts."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .network.actor import Actor

DIGEST = "a4ecdb6858624ebeb12ef91a6e1c899189d3dc06f15a782376847ecdd43ecf0d"
N = 100


def successor(tour):
    return torch.empty_like(tour).scatter_(1, tour, tour.roll(-1, 1))


def reverse_segment(tour, pair):
    """Inclusive, directed, cyclic [i,j] reversal, then rotate city 0 to the front."""
    n = tour.size(1)
    i, j = tour.argsort().gather(1, pair).unbind(1)
    p = torch.arange(n, device=tour.device)[None, :]
    inside = (p - i[:, None]) % n <= ((j - i) % n)[:, None]
    src = torch.where(inside, ((i + j)[:, None] - p) % n, p)
    # City zero used to be at column 0. The inversion is its own inverse.
    return tour.gather(1, src.gather(1, (p + src[:, :1]) % n))


def cost(x, tour):
    nxt = successor(tour)
    return (x.gather(1, nxt.unsqueeze(-1).expand_as(x)) - x).norm(dim=2).sum(1)


def greedy(x):
    b, n, _ = x.shape
    used = torch.zeros(b, n, device=x.device, dtype=torch.bool)
    tour = torch.zeros(b, n, device=x.device, dtype=torch.long)
    for j in range(1, n):
        prev = tour[:, j - 1 : j]
        used.scatter_(1, prev, True)
        dist = (x - x.gather(1, prev.unsqueeze(-1).expand(-1, -1, 2))).norm(dim=2)
        tour[:, j] = dist.masked_fill(used, torch.inf).argmin(1)
    return tour


@dataclass
class State:
    x: torch.Tensor
    tour: torch.Tensor
    best: torch.Tensor
    length: torch.Tensor
    stall: torch.Tensor
    last: torch.Tensor

    @classmethod
    def initial(cls, x):
        tour = greedy(x)
        return cls(
            x,
            tour,
            tour.clone(),
            cost(x, tour),
            torch.zeros_like(tour[:, 0]),
            torch.zeros_like(tour[:, :2]),
        )

    def reset(self, reset):
        self.tour = torch.where(reset[:, None], self.best, self.tour)
        self.stall = self.stall.masked_fill(reset, 0)


def advance(s, pair):
    tour = reverse_segment(s.tour, pair)
    length = cost(s.x, tour)
    improved = length < s.length
    s.best = torch.where(improved[:, None], tour, s.best)
    s.length = torch.minimum(s.length, length)
    s.stall = (s.stall + 1).masked_fill(improved, 0)
    s.tour, s.last = tour, pair
    return length


class Solver:
    def __init__(self, weights: Path, device="cpu"):
        self.device = torch.device(device)
        if sha256(weights.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Unexpected official TSP100 checkpoint checksum")
        actor = Actor("tsp", 64, 64, 4, 4, 3, "layer", 6.0, N)
        ckpt = torch.load(weights, weights_only=True, map_location="cpu")
        actor.load_state_dict(ckpt["actor"], strict=True)
        self.actor = actor.to(device).eval().requires_grad_(False)
        self.pattern = actor.embedder.pattern.to(device)
        self.eye = torch.eye(N, dtype=torch.bool, device=device)
        self.calls = 0  # count single-instance forward passes, including all branches

    def logits(self, s):
        self.calls += len(s.x)
        h = self.actor.embedder.embedder(s.x)
        p = self.pattern[s.tour.argsort(1)]
        h, p = self.actor.encoder(h, p)
        scores = self.actor.decoder(h, p, None).tanh() * self.actor.range
        scores.masked_fill_(self.eye, -1e20)
        i, j = s.last.unbind(1)
        b = torch.arange(len(i), device=s.x.device)
        scores[b, i, j] = -1e20
        scores[b, j, i] = -1e20
        return scores.flatten(1)


@torch.inference_mode()
def search(model, coords, seed, budgets):
    """一次搜索在各预算节点截取最优解和截至该步的最近 40 个提案。"""
    from collections import deque

    x = torch.as_tensor(coords, dtype=torch.float32, device=model.device)
    s = State.initial(x)
    uniform = np.random.default_rng(seed).random((max(budgets), len(x)))
    history = deque(maxlen=40)
    snapshots = []
    for t, u in enumerate(torch.from_numpy(uniform).to(model.device), 1):
        cdf = model.logits(s).softmax(1).cumsum(1, dtype=torch.float64)
        action = torch.searchsorted(cdf, u[:, None] * cdf[:, -1:], right=True).flatten()
        advance(s, torch.stack((action // N, action % N), 1))
        history.append(s.tour.to(torch.uint8))
        s.reset(s.stall >= 250)
        if t in budgets:
            snapshots.append(
                (
                    s.best.cpu().numpy().copy(),
                    torch.stack(list(history)).cpu().numpy(),
                    s.length.cpu().numpy().copy(),
                )
            )
    return snapshots


def sample(root):
    """Check the packaged solver on the same held-out samples as the audit."""
    torch.set_num_threads(1)
    model = Solver(root / "P10/experiment/weights/tsp100-epoch-195.pt")
    for folder in ["P10/p10out", "P10B/out", "P10C/out"]:
        with np.load(root / folder / "cache/test/00000.npz") as z:
            runs = search(model, z["coords"], int(z["seeds"][1]), z["budgets"].tolist())
            for j, result in enumerate(runs):
                for key, value in zip(
                    ("tour", "history", "length"), result, strict=True
                ):
                    assert np.array_equal(value, z[key][j, 0]), (folder, j, key)
        print(folder, "group 0 stream 0, all checkpoints exact", flush=True)
