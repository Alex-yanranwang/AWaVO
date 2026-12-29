"""Task definitions. Keep raw returns separate from any plot conventions."""
import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control.acrobot import AcrobotEnv

from .gym_constraints import acrobot_cost, cartpole_cost, height


class AcrobotHeight(AcrobotEnv):
    """Gymnasium dynamics, reward at height >= 0.5, 500-step horizon.

    The optional time-to-goal variant uses Gym's -1/0 reward convention.
    """
    def __init__(self, time_to_goal=False):
        super().__init__()
        self.time_to_goal = time_to_goal

    def _terminal(self):
        return self.time_to_goal and bool(height(self._get_ob()) >= .5)

    def step(self, action):
        s, r, term, trunc, info = super().step(action)
        if not self.time_to_goal:
            r = float(height(s) >= .5)
        return s, r, term, trunc, info


def make_gym_env(name):
    if name == "cartpole":
        env = gym.make("CartPole-v1", max_episode_steps=200)
        return env, cartpole_cost, np.array([50., 50.], np.float32)
    if name in ("acrobot", "acrobot-time"):
        env = gym.wrappers.TimeLimit(AcrobotHeight(name == "acrobot-time"), 500)
        return env, acrobot_cost, np.array([50., 50.], np.float32)
    raise ValueError(f"Unknown Gym task: {name}")


def make_task(name, guard_task=None):
    if name.startswith("guard-"):
        from .guard_adapter import make_guard_env
        return make_guard_env(name, guard_task)
    if guard_task is not None:
        raise ValueError("--guard-task requires a GUARD environment")
    return make_gym_env(name)
