"""Exact FP32 reuse for the first dual-aspect attention layer of the frozen actor.
No reuse across different coordinate tensors. Keep positional and mixed branches dynamic.
"""

from pathlib import Path
import torch
from rsi.solver import Solver, cost
from storage import SRC


class CachedSolver(Solver):
    def prepare(self, x):
        self.coordinates = x
        self.node = self.actor.embedder.embedder(x)
        a = self.actor.encoder[0].MHA_sublayer.MHA
        b, n, d = self.node.size()
        self.rows = torch.arange(b, device=x.device)
        self.cols = torch.arange(n, device=x.device)[None, :]
        self.shape = (a.n_heads, b, n, -1)
        self.valshape = (2, a.n_heads, b, n, -1)
        h = self.node.contiguous().view(-1, d)
        q = torch.matmul(h, a.W_query_node).view(self.shape)
        k = torch.matmul(h, a.W_key_node).view(self.shape)
        self.v = torch.matmul(h, a.W_val_node).view(self.valshape)
        self.attn = torch.softmax(
            a.norm_factor * torch.matmul(q, k.transpose(2, 3)), dim=-1
        )
        self.static_head = torch.matmul(self.attn, self.v[0])

    def first_layer(self, p):
        layer = self.actor.encoder[0]
        sub = layer.MHA_sublayer
        a = sub.MHA
        b, n, d = p.size()
        pos = p.contiguous().view(-1, d)
        q = torch.matmul(pos, a.W_query_pos).view(self.shape)
        k = torch.matmul(pos, a.W_key_pos).view(self.shape)
        v = torch.matmul(pos, a.W_val_pos).view(self.valshape)
        attn = torch.softmax(a.norm_factor * torch.matmul(q, k.transpose(2, 3)), dim=-1)
        hn = torch.cat((self.static_head, torch.matmul(attn, self.v[1])), -1)
        hp = torch.cat((torch.matmul(self.attn, v[0]), torch.matmul(attn, v[1])), -1)

        def out(h, w):
            return torch.mm(
                h.permute(1, 2, 0, 3).contiguous().view(-1, a.n_heads * 2 * a.val_dim),
                w.view(-1, a.embed_dim),
            ).view(b, n, a.embed_dim)

        h = sub.Norm(out(hn, a.W_out_node) + self.node)
        p = sub.Norm(out(hp, a.W_out_pos) + p)
        return layer.FFandNorm_sublayer(h, p)

    def logits(self, s):
        self.calls += len(s.x)
        if getattr(self, "coordinates", None) is not s.x:
            self.prepare(s.x)
        # A valid tour is a permutation. Invert it once for both the network and 2-opt.
        s._index = torch.empty_like(s.tour).scatter_(
            1, s.tour, self.cols.expand_as(s.tour)
        )
        s._cols = self.cols
        h, p = self.first_layer(self.pattern[s._index])
        h, p = self.actor.encoder[1](h, p)
        h, p = self.actor.encoder[2](h, p)
        scores = self.actor.decoder(h, p, None).tanh() * self.actor.range
        scores.masked_fill_(self.eye, -1e20)
        i, j = s.last.unbind(1)
        scores[self.rows, i, j] = -1e20
        scores[self.rows, j, i] = -1e20
        return scores.flatten(1)


def move(s, pair):
    i, j = s._index.gather(1, pair).unbind(1)
    p = s._cols
    n = s.tour.size(1)
    inside = (p - i[:, None]) % n <= ((j - i) % n)[:, None]
    src = torch.where(inside, ((i + j)[:, None] - p) % n, p)
    tour = s.tour.gather(1, src.gather(1, (p + src[:, :1]) % n))
    length = cost(s.x, tour)
    better = length < s.length
    s.best = torch.where(better[:, None], tour, s.best)
    s.length = torch.minimum(s.length, length)
    s.stall = (s.stall + 1).masked_fill(better, 0)
    s.tour, s.last = tour, pair
    return length


def make(device):
    return CachedSolver(SRC / "tsp100-epoch-195.pt", device)


def enable():
    # The ordinary launchers never import this module. Keep distinct manifest hashes.
    import runner, search, storage

    signature = storage.sha(
        (storage.search_id() + "|" + storage.file_id(Path(__file__))).encode()
    )
    search.solver = make
    search.advance = move
    runner.search_id = lambda: signature
    runner.MODEL = None
