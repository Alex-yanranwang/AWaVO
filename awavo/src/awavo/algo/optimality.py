"""Optimality likelihood and action posterior for Wasserstein Variational Inference (WVI)."""
import math
import torch


def active_constraint(costs, limits, tolerance):
    """ORPO-DR constraint estimation (Algorithm 1). Select the largest violation."""
    excess = costs.mean(0) - limits - tolerance
    return int(excess.argmax()) if excess.max() > 0 else None


@torch.no_grad()
def posterior_mass(log_prior, atoms, beta_r, beta_g):
    """Weight the action prior by the optimality likelihood averaged over return atoms.

    atoms [batch, actions, reward+costs, quantiles]. Approximate conditional
    independence between heads. Centering across actions cancels on normalization.
    """
    coeff = atoms.new_full((atoms.size(-2), 1), -beta_g)
    coeff[0] = beta_r
    scores = (atoms - atoms.mean(dim=1, keepdim=True)) * coeff
    log_lik = torch.logsumexp(scores, dim=-1) - math.log(atoms.size(-1))
    return (log_prior + log_lik.sum(-1)).softmax(-1)
