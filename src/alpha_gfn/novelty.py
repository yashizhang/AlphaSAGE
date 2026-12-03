"""Ridge residual novelty in the span of the current factor pool."""

import torch

from .interaction import ridge_weights


def residual_fraction(gram, cross, energy, ridge):
    if gram.numel() == 0:
        return float(energy > 0)
    penalty = ridge * gram.diagonal().mean().clamp_min(1e-12)
    weights = ridge_weights(gram, cross, penalty)
    residual = energy - 2 * (weights @ cross) + weights @ gram @ weights
    return (residual / (energy + 1e-12)).clamp(0, 1).item()


class PoolSpan:
    def __init__(self, pool, ridge):
        self.pool = pool
        self.ridge = ridge
        self.ids = ()
        self.panel = None
        self.gram = None

    def sync(self):
        values = self.pool.values[:self.pool.size]
        ids = tuple(map(id, values))
        if ids == self.ids:
            return
        old = {key: i for i, key in enumerate(self.ids)}
        kept = [i for i, key in enumerate(ids) if key in old]
        added = [i for i, key in enumerate(ids) if key not in old]
        panel = torch.stack([value.flatten() for value in values])
        gram = panel.new_empty((len(ids), len(ids)), dtype=torch.float64)
        if kept:
            former = [old[ids[i]] for i in kept]
            gram[kept, :] = 0
            gram[torch.tensor(kept)[:, None], kept] = self.gram[torch.tensor(former)[:, None], former]
        if added:
            inner = (panel[added] @ panel.T / panel.shape[1]).double()
            gram[added] = inner
            gram[:, added] = inner.T
        self.ids, self.panel, self.gram = ids, panel, gram

    def novelty(self, value):
        if self.pool.size == 0:
            return 1.0
        self.sync()
        flat = value.flatten()
        energy = (flat @ flat / flat.numel()).double()
        cross = (self.panel @ flat / flat.numel()).double()
        return residual_fraction(self.gram, cross, energy, self.ridge)
