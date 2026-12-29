"""AWaVO policy updating and inference execution (Algorithms 1 and 2)."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from awavo.algo.gswd import sliced_w1
from awavo.algo.optimality import active_constraint, posterior_mass
from awavo.dist.quantile import quantile_huber_loss
from awavo.utils.replay import Replay
from awavo.models.actors import Actor
from awavo.models.critics import QuantileCritic


@dataclass
class AWaVOConfig:
    gamma: float = .998
    tau_c: float = .5
    actor_lr: float = .0005
    critic_lr: float = .0005
    hidden: int = 128
    n_quantiles: int = 20
    horizon: int = 20
    batch_size: int = 128
    capacity: int = 1_000_000
    epochs: int = 3
    gae_lambda: float = .95
    clip: float = .2
    beta_r: float = .5
    beta_g: float = .5
    wvi_coef: float = .2
    entropy: float = .01
    slices: int = 4
    candidates: int = 8
    max_kl: float = .01
    estimator: str = "gae"


def returns(signals, gamma):
    """Discounted suffix sums within one episode, computed in float64."""
    factors = gamma ** np.arange(len(signals))[:, None]
    if factors[-1, 0] < 1e-250:
        # The fast vectorized formula underflows for very small discounts.
        acc = np.zeros_like(signals, dtype=np.float64)
        acc[-1] = signals[-1]
        for i in range(len(acc)-2, -1, -1):
            acc[i] = signals[i] + gamma*acc[i+1]
        return acc.astype(np.float32)
    return (np.cumsum((signals * factors)[::-1], axis=0)[::-1] / factors).astype(np.float32)


def targets(signal, v, z, cfg):
    """GAE and n-step distributional SARSA, ending at the finite task horizon."""
    t = len(signal)
    i = np.arange(t)
    stop = np.minimum(i + cfg.horizon, t)
    v = np.pad(v, ((0, 1), (0, 0)))
    adv = returns(signal + cfg.gamma * v[1:] - v[:-1], cfg.gamma * cfg.gae_lambda)
    total = np.pad(returns(signal, cfg.gamma), ((0, 1), (0, 0)))
    # A zero atom at the end handles both failure and finite-horizon timeout.
    z = np.pad(z, ((0, 1), (0, 0), (0, 0)))
    y = total[:-1, :, None] + (cfg.gamma ** (stop-i))[:, None, None] * (
        z[stop] - total[stop, :, None])
    return adv, y.astype(np.float32), total[0, 1:]


class AWaVOTrainer:
    """Optimality-Rectified Policy Optimization using Distributional Representation and WVI."""

    def __init__(self, obs_dim, actions, continuous, limits, cfg, device="cpu"):
        self.previous_branch = None
        self.replay = Replay(cfg.capacity)
        self.cfg, self.device = cfg, torch.device(device)
        self.limits = self.tensor(limits)
        self.actor = Actor(obs_dim, actions, continuous, cfg.hidden, cfg.slices).to(device)
        self.critic = QuantileCritic(obs_dim, actions, len(limits), cfg.n_quantiles, cfg.hidden).to(device)
        self.taus = (torch.arange(cfg.n_quantiles, device=device) + .5) / cfg.n_quantiles
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.continuous = continuous
        self.actions = actions

    def tensor(self, values):
        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def act(self, states, deterministic=False):
        s = self.tensor(states)
        if self.cfg.estimator != "direct":
            return self.actor.sample(s, deterministic).cpu().numpy()
        # Algorithm 2, lines 6-7. On a common finite support q=p attains
        # W1=0 on every slice. Draw from this posterior, not the prior.
        actions, _, p, _ = self.support(s, self.actor(s))
        ix = p.argmax(-1) if deterministic else torch.multinomial(p, 1).squeeze(-1)
        if self.continuous:
            return actions[torch.arange(len(ix), device=self.device), ix].cpu().numpy()
        return ix.cpu().numpy()

    @torch.no_grad()
    def support(self, s, params):
        """Enumerate all actions, or sample proposals from the previous Gaussian."""
        if self.continuous:
            noise = torch.randn(len(s), self.cfg.candidates, self.actions, device=self.device)
            a = (params[:, None] + noise * self.actor.std()).tanh()
            base = self.actor.log_prob(params[:, None], a)
            prior = torch.zeros_like(base)
        else:
            a = torch.eye(self.actions, device=self.device).expand(len(s), -1, -1)
            base = torch.zeros_like(params)
            prior = params.log_softmax(-1)
        states = s[:, None].expand(-1, a.size(1), -1)
        atoms = self.critic.posterior_atoms(states, a)
        p = posterior_mass(prior, atoms, self.cfg.beta_r, self.cfg.beta_g)
        v = (prior.softmax(-1).unsqueeze(-1) * atoms.mean(-1)).sum(1)
        return a, base, p, v

    def transport(self, s, params, support, base, posterior):
        logits = (self.actor.log_prob(params[:, None], support) - base
                  if self.continuous else params)
        q = logits.softmax(-1)
        dirs = self.actor.directions(s)
        # Reverse only the slice gradient. Maximize over unit directions,
        # minimize over policy masses. A minimizing slice could collapse.
        return sliced_w1(support, q, posterior, 2 * dirs.detach() - dirs)

    def direct_objective(self, s, params, support, branch):
        """Eq. 8. Retain dZ/da for continuous actions; enumerate discrete actions."""
        head = 0 if branch is None else 1 + branch
        self.critic.eval()
        self.critic.requires_grad_(False)
        try:
            if self.continuous:
                values = self.critic(s, params.tanh())[:, head].mean(-1)
            else:
                states = s[:, None].expand(-1, support.size(1), -1)
                qs = self.critic(states, support)[:, :, head].mean(-1)
                values = (params.softmax(-1) * qs).sum(-1)
        finally:
            self.critic.requires_grad_(True)
            self.critic.train()
        return values if branch is None else -values

    def critic_loss(self, pred, y):
        if self.cfg.estimator == "direct":
            # Equal atom weights. The empirical W1 is the L1 distance
            # between inverse CDFs on the uniform quantile grid.
            return (pred.sort(-1).values - y.sort(-1).values).abs().mean()
        return quantile_huber_loss(pred, y, self.taus)

    def update(self, episodes):
        cfg = self.cfg
        states, actions, signals = (np.concatenate(items) for items in zip(*episodes))
        s, a = self.tensor(states), self.tensor(actions)
        rep = a if self.continuous else F.one_hot(a.long(), self.actions).float()
        size = len(s)
        with torch.no_grad():
            old = self.actor(s)
            log_old = self.actor.log_prob(old, a)
            support, base, posterior, v = self.support(s, old)
            self.critic.eval()
            z = self.critic(s, rep).cpu().numpy()
            self.critic.train()
            v = v.cpu().numpy()
        boundaries = np.cumsum([0] + [len(ep[0]) for ep in episodes])
        data = [targets(signals[i:j], v[i:j], z[i:j], cfg)
                for i, j in zip(boundaries[:-1], boundaries[1:])]
        adv, y, costs = zip(*data)
        branch = active_constraint(self.tensor(np.stack(costs)), self.limits, cfg.tau_c)
        adv = self.tensor(np.concatenate(adv))
        adv = adv[:, 0] if branch is None else -adv[:, branch + 1]
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
        y = self.tensor(np.concatenate(y))
        # Critic fits all components. Only the actor changes direction.
        if branch != self.previous_branch:
            # Do not carry Adam momentum from a different objective.
            self.actor_opt.state.clear()
            self.previous_branch = branch
        before = [p.detach().clone() for p in self.actor.parameters()]
        stats = []
        actor_active = True
        for _ in range(cfg.epochs):
            for ix in torch.randperm(size, device=self.device).split(cfg.batch_size):
                z_hat = self.critic(s[ix], rep[ix])
                critic_loss = self.critic_loss(z_hat, y[ix])
                self.critic_opt.zero_grad(set_to_none=True)
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1., error_if_nonfinite=True)
                self.critic_opt.step()
                if not actor_active:
                    continue
                params = self.actor(s[ix])
                delta = self.actor.log_prob(params, a[ix]) - log_old[ix]
                ratio = delta.exp()
                kl = (ratio - 1 - delta).mean()
                if kl.item() > cfg.max_kl:
                    actor_active = False
                    continue
                if cfg.estimator == "direct":
                    surrogate = self.direct_objective(s[ix], params, support[ix], branch)
                else:
                    surrogate = torch.minimum(ratio * adv[ix],
                                              ratio.clamp(1-cfg.clip, 1+cfg.clip) * adv[ix])
                entropy = (self.actor.std().log().sum() if self.continuous else
                           -(params.softmax(-1) * params.log_softmax(-1)).sum(-1).mean())
                wvi = self.transport(s[ix], params, support[ix], base[ix], posterior[ix])
                loss = -surrogate.mean() - cfg.entropy * entropy + cfg.wvi_coef * wvi
                self.actor_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 1., error_if_nonfinite=True)
                self.actor_opt.step()
                stats.append([loss.item(), critic_loss.item(), wvi.item(), kl.item()])
        # Check the final step on the entire rollout. An early-stop test
        # before each minibatch alone cannot catch an oversized last step.
        with torch.no_grad():
            for _ in range(12):
                change = self.actor.log_prob(self.actor(s), a) - log_old
                if (change.exp() - 1 - change).mean() <= cfg.max_kl:
                    break
                for p, start in zip(self.actor.parameters(), before):
                    p.lerp_(start, .5)
        # Replay one minibatch of frozen n-step targets, never old policy ratios.
        if self.replay.rows:
            rs, ra, ry = self.replay.sample(cfg.batch_size, self.device)
            loss_q = self.critic_loss(self.critic(rs, ra), ry)
            self.critic_opt.zero_grad(set_to_none=True)
            loss_q.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 1., error_if_nonfinite=True)
            self.critic_opt.step()
        self.replay.add(s, rep, y)
        return dict(zip(("actor", "critic", "wvi", "kl"), np.mean(stats, axis=0).tolist()),
                    branch="reward" if branch is None else f"cost{branch+1}")
