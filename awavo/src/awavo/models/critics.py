"""Distributional representation of reward and constraint returns given a state-action pair."""
import torch
from torch import nn


class QuantileCritic(nn.Module):
    def __init__(self, obs_dim, actions, constraints, n_quantiles=20, hidden=128):
        super().__init__()
        self.heads = 1 + constraints
        self.n = n_quantiles
        self.net = nn.Sequential(nn.Linear(obs_dim + actions, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Dropout(.05), nn.Linear(hidden, self.heads * self.n))

    def forward(self, states, actions):
        z = self.net(torch.cat([states, actions], dim=-1))
        return z.unflatten(-1, (self.heads, self.n))

    def posterior_atoms(self, states, actions, samples=4):
        """Shared dropout masks sample last-layer weights from p_D(theta)."""
        h = self.net[:-2](torch.cat([states, actions], dim=-1))
        mask = torch.nn.functional.dropout(h.new_ones(samples, h.size(-1)), self.net[-2].p)
        z = self.net[-1](h.unsqueeze(-2) * mask)
        return z.unflatten(-1, (self.heads, self.n)).transpose(-3, -2).flatten(-2)
