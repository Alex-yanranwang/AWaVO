"""Stochastic policy and adaptive slicing head."""
import torch
from torch import nn


class Actor(nn.Module):
    def __init__(self, obs_dim, actions, continuous, hidden=128, slices=4):
        super().__init__()
        self.continuous = continuous
        self.actions = actions
        self.slices = slices
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh())
        self.head = nn.Linear(hidden, actions)
        nn.init.orthogonal_(self.head.weight, gain=.01)
        nn.init.zeros_(self.head.bias)
        if continuous:
            self.log_std = nn.Parameter(torch.full((actions,), -.5))
        self.slice_head = nn.Linear(hidden, actions * slices)

    def forward(self, s):
        return self.head(self.net(s))

    def directions(self, s):
        # Inner maximization must not change the policy trunk.
        return self.slice_head(self.net(s).detach()).view(-1, self.slices, self.actions)

    def std(self):
        return self.log_std.clamp(-3., .5).exp()

    def sample(self, s, deterministic=False):
        params = self(s)
        if self.continuous:
            z = params if deterministic else params + torch.randn_like(params) * self.std()
            return z.tanh()
        if deterministic:
            return params.argmax(-1)
        return torch.multinomial(params.softmax(-1), 1).squeeze(-1)

    def log_prob(self, params, actions):
        if not self.continuous:
            return params.log_softmax(-1).gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
        # Same tanh Jacobian in numerator and denominator of all policy ratios.
        raw = torch.atanh(actions.clamp(-.999999, .999999))
        return torch.distributions.Normal(params, self.std()).log_prob(raw).sum(-1)
