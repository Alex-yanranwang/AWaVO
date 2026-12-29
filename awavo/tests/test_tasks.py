import json
import os

import numpy as np
import pytest
import torch

from awavo.envs.guard_adapter import guard_cost
from awavo.envs.gym_constraints import cartpole_cost, acrobot_cost
from awavo.envs.gym_make import make_gym_env
from awavo.rollout import Pool
from awavo.scripts.eval import evaluate, load_policy
from awavo.scripts.train import parse_args, run, config


def test_cartpole_intervals_and_angle():
    for x in [-2.4, -2.2, -1.1, -.1, .1, 1.3, 2.2, 2.4]:
        np.testing.assert_equal(cartpole_cost(None, 1, 1, [x, 0, np.deg2rad(6), 0], False), [1, 0])
    np.testing.assert_equal(cartpole_cost(None, 0, 1, [.5, 0, -.12, 0], False), [0, 1])
    env, _, _ = make_gym_env("cartpole")
    assert env.spec.max_episode_steps == 200
    env.close()


def test_acrobot_uses_positive_torque_and_relative_velocity():
    obs = [1, 0, 1, 0, -1., 2.]
    for a in [0, 1]:
        np.testing.assert_equal(acrobot_cost(obs, a, 0, None, False), [0, 0])
    np.testing.assert_equal(acrobot_cost(obs, 2, 0, None, False), [0, 1])
    env, _, _ = make_gym_env("acrobot")
    env.reset(seed=0)
    env.unwrapped.state = np.array([np.pi, 0., 0., 0.])
    _, r, terminal, _, _ = env.step(1)
    assert r == 1 and not terminal
    for _ in range(499):
        _, _, terminal, truncated, _ = env.step(1)
    assert not terminal and truncated
    env.close()


def test_missing_guard_cost_fails():
    with pytest.raises(RuntimeError, match="missing cost"):
        guard_cost(None, None, 0, None, False, {})


@pytest.mark.parametrize("name,lr", [("cartpole", .0005), ("acrobot", .005), ("guard-drone", .001)])
def test_table2(name, lr):
    cfg = config(parse_args(["--env", name]))
    assert cfg.actor_lr == cfg.critic_lr == lr
    assert (cfg.batch_size, cfg.hidden, cfg.capacity, cfg.gamma, cfg.horizon) == (128, 128, 10**6, .998, 20)


@pytest.mark.parametrize("estimator", ["gae", "direct"])
def test_seeded_training_validation_and_checkpoint(tmp_path, estimator):
    args = parse_args(["--env", "cartpole", "--estimator", estimator, "--episodes", "8", "--rollouts", "4",
                       "--eval-every", "4", "--eval-episodes", "3", "--test-episodes", "4",
                       "--logdir", str(tmp_path)])
    result = run(args)
    folder = tmp_path / "cartpole" / "seed0"
    assert json.loads((folder / "results.json").read_text()) == result
    agent, pool, _ = load_policy(folder / "selected.pt", "cpu")
    state = torch.get_rng_state()
    assert evaluate(agent, pool, 4, 20_000_000) == result["selected"]
    assert torch.equal(state, torch.get_rng_state())
    pool.close()
    assert run(args) == result


@pytest.mark.skipif(not os.environ.get("TEST_GUARD"), reason="requires official GUARD")
@pytest.mark.parametrize("env,dim", [("guard-walker", 10), ("guard-drone", 4)])
def test_guard_rollout(env, dim):
    pool = Pool(env, 1)
    try:
        tr = pool.trainer(config(parse_args(["--env", env])), "cpu")
        eps = pool.collect(tr, 1, 5)
        assert eps[0][1].shape == (500, dim)
        assert np.isfinite(tr.update(eps)["wvi"])
    finally:
        pool.close()


@pytest.mark.skipif(not os.environ.get("TEST_GUARD"), reason="requires official GUARD")
def test_drone_global_rng_isolation():
    pool = Pool("guard-drone", 1)
    try:
        tr = pool.trainer(config(parse_args(["--env", "guard-drone"])), "cpu")
        np.random.seed(44)
        want = np.random.rand()
        np.random.seed(44)
        a = evaluate(tr, pool, 1, 101)
        assert np.random.rand() == want
        np.random.seed(123)
        b = evaluate(tr, pool, 1, 101)
        assert a == b
    finally:
        pool.close()
