"""Collect complete finite-horizon episodes and keep independent raw metrics."""
import numpy as np
from awavo.envs.gym_make import make_task
from awavo.envs.space import infer_act_space
from awavo.algo.trainer import AWaVOTrainer, returns


class Pool:
    def __init__(self, name, count, task=None):
        self.envs = []
        self.name = name
        for _ in range(count):
            env, self.cost, self.limits = make_task(name, task)
            self.envs.append(env)
        space, self.actions = infer_act_space(env)
        self.continuous = space == "continuous"
        self.obs_dim = env.observation_space.shape[0]
        if name == "cartpole":
            self.scale = np.array([1, 1, .1, 1], np.float32)
        elif name.startswith("acrobot"):
            self.scale = np.array([1, 1, 1, 1, 2, 4], np.float32)
        else:
            self.scale = np.ones(self.obs_dim, np.float32)

    def trainer(self, cfg, device):
        return AWaVOTrainer(self.obs_dim, self.actions, self.continuous, self.limits, cfg, device)

    def close(self):
        for env in self.envs:
            env.close()

    def collect(self, agent, count, seed, deterministic=False):
        if not 1 <= count <= len(self.envs):
            raise ValueError("Invalid number of simultaneous episodes")
        if not self.continuous:
            return self._collect(agent, count, seed, deterministic)
        # GUARD uses both Engine.rs and global numpy.random for 3D heights.
        # Isolate the global stream so validation cannot perturb training.
        state = np.random.get_state()
        try:
            np.random.seed(seed % 2**32)
            return self._collect(agent, count, seed, deterministic)
        finally:
            np.random.set_state(state)

    def _collect(self, agent, count, seed, deterministic):
        envs = self.envs[:count]
        obs = [env.reset(seed=seed+i)[0] for i, env in enumerate(envs)]
        alive = list(range(len(envs)))
        paths = [[] for _ in envs]
        while alive:
            batch = np.stack([obs[i] for i in alive]) / self.scale
            actions = agent.act(batch, deterministic)
            following = []
            for i, x, a in zip(alive, batch, actions):
                env = envs[i]
                if self.continuous:
                    bounds = env.action_space
                    action = bounds.low + .5 * (a+1) * (bounds.high-bounds.low)
                else:
                    action = int(a)
                nxt, r, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                g = self.cost(obs[i], action, r, nxt, done, info)
                paths[i].append((x, a, (r, *g)))
                obs[i] = nxt
                if not done:
                    following.append(i)
            alive = following
        return [tuple(np.asarray(x, np.float32) for x in zip(*path)) for path in paths]


def metrics(episodes, gamma, limits):
    totals = np.stack([ep[2].sum(axis=0) for ep in episodes])
    discounted = np.stack([returns(ep[2], gamma)[0] for ep in episodes])
    out = {"return": float(totals[:, 0].mean()), "return_std": float(totals[:, 0].std()),
           "feasible_fraction": float((totals[:, 1:] <= limits).all(1).mean()),
           "mean_length": float(np.mean([len(ep[0]) for ep in episodes]))}
    for i in range(1, totals.shape[1]):
        out[f"cost{i}"] = float(totals[:, i].mean())
        out[f"discounted_cost{i}"] = float(discounted[:, i].mean())
    return out
