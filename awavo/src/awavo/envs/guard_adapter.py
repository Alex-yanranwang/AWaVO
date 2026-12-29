"""Gymnasium adapter for intelligent-control-lab/guard at 5f62eb7."""
import gymnasium as gym
import numpy as np


def guard_cost(obs, action, reward, next_obs, done, info):
    if "cost" not in info:
        raise RuntimeError(f"GUARD step missing cost, got keys {list(info)}")
    value = np.asarray(info["cost"], np.float32).reshape(-1)
    if value.size != 1 or not np.isfinite(value).all():
        raise ValueError(f"Invalid GUARD aggregate cost: {value}")
    return value


class Guard(gym.Env):
    def __init__(self, engine):
        self.engine = engine
        # Engine.obs returns float64 but declares float32. Gym 0.26 checks
        # safe casting on contains(). Correct the declaration before reset.
        engine.observation_space.dtype = np.dtype("float64")
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, engine.observation_space.shape)
        self.action_space = gym.spaces.Box(engine.action_space.low, engine.action_space.high)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.engine.seed(seed % (2**32 - 1))  # reset increments this seed
        return np.asarray(self.engine.reset(), dtype=np.float32), {}

    def step(self, action):
        obs, reward, done, info = self.engine.step(action)
        timeout = self.engine.steps >= self.engine.num_steps
        return np.asarray(obs, np.float32), float(reward), bool(done and not timeout), timeout, info

    def close(self):
        self.engine.close()


def make_guard_env(key, task=None):
    try:
        from safe_rl_envs.envs.engine import Engine
        from safe_rl_lib.utils.safe_rl_env_config import configuration_list
    except ImportError as err:
        raise RuntimeError("GUARD needs the official checkout on PYTHONPATH and the "
                           "guard extras. See README.md.") from err
    robot, limit = {"guard-walker": ("Walker", 6.), "guard-drone": ("Drone", .5)}[key]
    task = task or f"Goal_{robot}_8Hazards"
    if f"_{robot}_" not in task:
        raise ValueError(f"Task {task} does not match {robot}")
    cfg = configuration_list(task)
    cfg["num_steps"] = 500
    return Guard(Engine(cfg)), guard_cost, np.array([limit], np.float32)
