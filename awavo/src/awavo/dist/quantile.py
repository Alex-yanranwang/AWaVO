"""Pairwise quantile regression for a uniform mixture of target atoms."""
import torch


def quantile_huber_loss(pred, target, taus, kappa=1.0):
    if pred.shape[:-1] != target.shape[:-1] or pred.size(-1) != taus.numel():
        raise ValueError("Quantile batch dimensions or fraction count do not match")
    if kappa <= 0:
        raise ValueError("kappa must be positive")
    delta = target.detach().unsqueeze(-2) - pred.unsqueeze(-1)
    absolute = delta.abs()
    huber = torch.where(absolute <= kappa, .5 * delta.square() / kappa,
                        absolute - .5 * kappa)
    weight = (taus.reshape(-1, 1) - (delta < 0).to(delta.dtype)).abs()
    return (weight * huber).mean()
