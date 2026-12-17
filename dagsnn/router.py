"""Shared topology-aware router. Targets are never read by scores() or route()."""

import torch
from torch import nn
from torch.nn import functional as F


def select(scores, candidates, k, tau=None):
    # Stable ranks also define a deterministic tie break for historical tasks.
    masked = scores.masked_fill(~candidates, -torch.inf)
    order = masked.argsort(dim=-1, descending=True, stable=True)
    hard = (order.argsort(-1) < k[..., None]) & candidates
    if tau is None:
        return hard
    boundary = order.gather(-1, (k - 1).clamp_min(0)[..., None])
    threshold = scores.detach().gather(-1, boundary)
    valid = (k > 0) & (k < candidates.sum(-1))
    soft = ((scores - threshold.nan_to_num()) / tau).sigmoid() * candidates * valid[..., None]
    return hard.float() + (soft - soft.detach())


def margin(scores, candidates, target, gap):
    pos, neg = candidates & target, candidates & ~target
    lo = scores.masked_fill(~pos, torch.inf).amin(-1)
    hi = scores.masked_fill(~neg, -torch.inf).amax(-1)
    valid = pos.any(-1) & neg.any(-1)
    return F.relu(hi - lo + gap).sum() / valid.sum().clamp_min(1)


class Router(nn.Module):
    def __init__(self, model, cfg):
        super().__init__()
        self.cfg = cfg
        n, d, h = cfg.steps, cfg.dim, cfg.hidden
        self.parents = (
            [[], [0]]
            + [[b + 1 for b in model.spec.inputs(i)] for i in range(cfg.nodes)]
            + [[i + 2 for i in model.spec.sinks]]
        )
        self.task = nn.Parameter(torch.randn(n, h))
        self.position = nn.Parameter(torch.randn(len(self.parents), h))
        self.gru = nn.GRUCell(2 * h, h)
        self.stem = nn.Linear(h, d)
        self.channel = nn.Linear(h, 2 * d)
        self.edge = nn.Sequential(nn.Linear(2 * h, h), nn.Tanh(), nn.Linear(h, 1))
        dst = [i + 2 for i in model.gated_nodes] + [len(self.parents) - 1]
        edges = [(j, i) for i in dst for j in self.parents[i]]
        self.register_buffer("ends", torch.tensor(edges).T.contiguous())
        sizes = torch.tensor(model.edge_sizes)
        self.register_buffer("valid", torch.arange(int(sizes.max())) < sizes[:, None])
        self.register_buffer("edge_k", (sizes * cfg.rho_edge + 0.5).long().clamp_min(1))
        self.register_buffer("group", torch.arange(len(sizes)).repeat_interleave(sizes))
        self.register_buffer("slot", self.valid.nonzero()[:, 1])
        shape = (len(model.masked), d)
        # The first owner determines whether a channel was available at task t.
        self.register_buffer("owner", torch.full(shape, n, dtype=torch.long))
        self.register_buffer("budget", torch.zeros(n, 2, shape[0], dtype=torch.long))
        self.register_buffer("sim", torch.zeros(n, n))
        self.register_buffer("proto", torch.zeros(n, d))
        self.register_buffer("target_c", torch.zeros(n, *shape, dtype=torch.bool))
        self.register_buffer("target_e", torch.zeros(n, model.n_e, dtype=torch.bool))

    @torch.no_grad()
    def allocate(self, t, similarities):
        c = self.cfg
        self.sim[t, :t] = similarities
        free = (self.owner >= t).sum(-1)
        width = max(1, int(c.dim * c.rho + 0.5))
        remaining = c.steps - t
        if t:
            similarity = self.calibrated(similarities.max())
            factor = 1 + c.adapt * (1 - 2 * similarity)
            new = (free / remaining * factor + 0.5).long()
            if remaining == 1:
                new = free
        else:
            new = torch.full_like(free, max(1, int(c.dim * c.initial + 0.5)))
        # Reserve one per remaining task whenever the layer can afford it.
        cap = (free - remaining + 1).clamp_min(1).minimum(free)
        new = new.clamp(1, width).minimum(cap)
        self.budget[t, 0] = new
        self.budget[t, 1] = (width - new).minimum(c.dim - free)

    def calibrated(self, x):
        return ((x - self.cfg.sim_low) / (self.cfg.sim_high - self.cfg.sim_low)).clamp(0, 1)

    def scores(self, count, start=0):
        task = self.task[start:count]
        states = []
        for i, parents in enumerate(self.parents):
            pooled = None if not parents else torch.stack([states[j] for j in parents]).mean(0)
            states.append(self.gru(torch.cat([task, self.position[i].expand_as(task)], -1), pooled))
        h = torch.stack(states, 1)
        channel = torch.cat(
            [self.stem(h[:, :1]), self.channel(h[:, 1:-1]).reshape(count - start, -1, self.cfg.dim)], 1
        )
        a, b = self.ends
        edge = self.edge(torch.cat([h[:, a], h[:, b]], -1)).squeeze(-1)
        ids = torch.arange(start, count, device=h.device)[:, None, None]
        free = self.owner >= ids
        # Bias reuse toward similar first owners, without looking up target masks.
        prior = self.calibrated(self.sim[start:count, self.owner.clamp_max(self.cfg.steps - 1)])
        channel = channel + self.cfg.prior * prior.masked_fill(free, 0)
        return channel, edge, free

    def padded(self, e):
        out = e.new_zeros(*e.shape[:-1], *self.valid.shape)
        out[..., self.group, self.slot] = e
        return out

    def route(self, t, tau=None, scores=None):
        c, e, free = self.scores(t + 1, t) if scores is None else scores
        new = select(c[-1], free[-1], self.budget[t, 0], tau)
        old = select(c[-1], ~free[-1], self.budget[t, 1], tau)
        edges = select(self.padded(e[-1]), self.valid, self.edge_k, tau)
        return (new + old).flatten(), edges[self.group, self.slot]

    def loss(self, t, scores):
        c, e, free = (s[:t] for s in scores)
        if not t or not self.cfg.alpha:
            return c.new_zeros(())
        gap = self.cfg.margin
        return (
            margin(c, free, self.target_c[:t], gap)
            + margin(c, ~free, self.target_c[:t], gap)
            + margin(self.padded(e), self.valid, self.padded(self.target_e[:t]), gap)
        ) / 3

    @torch.no_grad()
    def record(self, t, channels, edges, effective):
        self.target_c[t].copy_(channels.view_as(self.owner))
        self.target_e[t].copy_(edges)
        self.owner.masked_fill_(effective.view_as(self.owner) & (self.owner == self.cfg.steps), t)
