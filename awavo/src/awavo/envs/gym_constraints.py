"""Appendix E.2 and Xu et al. (2021), supplement A. Angles are radians."""
import numpy as np

BANDS = ((-2.4, -2.2), (-1.3, -1.1), (-.1, .1), (1.1, 1.3), (2.2, 2.4))
ANGLE = np.deg2rad(6)


def cartpole_cost(obs, action_idx, reward, next_obs, done, info=None):
    x, _, theta, _ = next_obs
    # Cast the endpoints to the observation dtype for closed intervals.
    x = np.float32(x)
    return np.array([any(lo <= x <= hi for lo, hi in FLOAT_BANDS),
                     abs(theta) > np.float32(ANGLE)], dtype=np.float32)


FLOAT_BANDS = np.asarray(BANDS, dtype=np.float32).tolist()


def acrobot_cost(obs, action_idx, reward, next_obs, done, info=None):
    # Acrobot actions {0, 1, 2} apply {-1, 0, +1} Nm. Test velocity
    # before applying the torque, not the response after integration.
    return np.asarray([action_idx == 2 and obs[4] > 0,
                       action_idx == 2 and obs[5] > 0], dtype=np.float32)


def height(s):
    c1, s1, c2, s2 = s[:4]
    return -c1 - (c1 * c2 - s1 * s2)
