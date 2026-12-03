"""Training-only ridge utility for pair rewards and archive diagnostics."""

import torch


def normalized(panel):
    from alphagen.models.alpha_pool import AlphaPool

    return AlphaPool._normalize_by_day(panel).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)


def training_blocks(n_days, horizon):
    """Score on the last third; fit labels must mature before the first score day."""
    cutoff = 2 * n_days // 3
    if cutoff <= horizon:
        raise ValueError("The training period is too short for a purged ridge split")
    return slice(0, cutoff - horizon), slice(cutoff, n_days)


def moments(panel, target):
    n = len(target)
    return (panel.T @ panel / n).double(), (panel.T @ target / n).double(), target.square().mean().double()


def ridge_weights(gram, cross, penalty):
    eye = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
    return torch.linalg.solve(gram + penalty * eye, cross.unsqueeze(-1)).squeeze(-1)


def negative_mse(weights, gram, cross, energy):
    return (
        2 * (weights * cross).sum(dim=-1)
        - torch.einsum("...i,...ij,...j->...", weights, gram, weights)
        - energy
    )


def subset(stats, indices):
    matrix, cross, energy = stats
    return matrix[indices[..., :, None], indices[..., None, :]], cross[indices], energy
