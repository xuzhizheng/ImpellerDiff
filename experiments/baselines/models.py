"""Conditional models for normalized continuous geometries with a zero-angle atom."""

import copy

import torch
from torch import nn


def net(i, o):
    return nn.Sequential(
        nn.Linear(i, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, o)
    )


class Distribution(nn.Module):
    def __init__(self, kind, d, k=4):
        super().__init__()
        self.kind, self.d, self.k = kind, d, k
        if kind == "MDN":
            self.params = net(1, k * (2 * d + 1))
        elif kind == "cVAE":
            self.encoder = net(d + 1, 2 * d)
            self.decoder = net(d + 1, 2 * d)
        else:
            self.layers = nn.ModuleList(net(d + 1, 2 * d) for _ in range(6))

    def transform(self, x, c, reverse=False):
        det = 0
        for i in reversed(range(len(self.layers))) if reverse else range(len(self.layers)):
            mask = torch.arange(self.d, device=c.device) % 2 == i % 2
            s, t = self.layers[i](torch.cat((x * mask, c), 1)).chunk(2, 1)
            s = s.tanh() * (~mask)
            t = t * (~mask)
            x = (x - t) * (-s).exp() if reverse else x * s.exp() + t
            det = det + s.sum(1)
        return x, det

    def mixture(self, c):
        p = self.params(c).reshape(-1, self.k, 2 * self.d + 1)
        return p[:, :, 0], p[:, :, 1 : self.d + 1], p[:, :, self.d + 1 :].clamp(-4, 3)

    def loss(self, x, c):
        if self.kind == "MDN":
            w, m, s = self.mixture(c)
            ll = (-0.5 * ((x[:, None] - m) * (-s).exp()).square() - s).sum(2)
            return -torch.logsumexp(w.log_softmax(1) + ll, 1).mean()
        if self.kind == "cINN":
            z, det = self.transform(x, c)
            return (0.5 * z.square().sum(1) - det).mean()
        m, s = self.encoder(torch.cat((x, c), 1)).chunk(2, 1)
        s = s.clamp(-4, 2)
        z = m + s.exp() * torch.randn_like(m)
        mu, scale = self.decoder(torch.cat((z, c), 1)).chunk(2, 1)
        scale = scale.clamp(-4, 3)
        return (
            (
                0.5 * ((x - mu) * (-scale).exp()).square()
                + scale
                + 0.5 * (m.square() + (2 * s).exp() - 1 - 2 * s)
            )
            .sum(1)
            .mean()
        )

    def sample(self, c):
        z = torch.randn(len(c), self.d, device=c.device)
        if self.kind == "cINN":
            return self.transform(z, c, True)[0]
        if self.kind == "MDN":
            w, m, s = self.mixture(c)
            ids = w.softmax(1).multinomial(1).flatten()
            row = torch.arange(len(c), device=c.device)
            return m[row, ids] + s[row, ids].exp() * z
        m, s = self.decoder(torch.cat((z, c), 1)).chunk(2, 1)
        return m + s.clamp(-4, 3).exp() * torch.randn_like(m)


def fit(model, x, c, xv, cv, loss):
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = float("inf")
    for epoch in range(50):
        for ids in torch.randperm(len(x), device=x.device).split(1024):
            opt.zero_grad()
            val = loss(x[ids], c[ids])
            val.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            v = float(loss(xv, cv))
        if v < best - 1e-4:
            best, step, state = v, epoch, copy.deepcopy(model.state_dict())
        elif epoch - step >= 6:
            break
    model.load_state_dict(state)
    return best
