"""Supported Gymnasium action spaces."""
import gymnasium as gym


def infer_act_space(env):
    space = env.action_space
    if isinstance(space, gym.spaces.Discrete) and space.start == 0:
        return "discrete", int(space.n)
    if isinstance(space, gym.spaces.Box) and len(space.shape) == 1 and space.is_bounded():
        return "continuous", space.shape[0]
    raise ValueError(f"Unsupported action space: {space}")
