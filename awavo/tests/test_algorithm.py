import numpy as np
import pytest
import torch

from awavo.algo.gswd import sliced_w1
from awavo.algo.optimality import active_constraint, posterior_mass
from awavo.algo.trainer import AWaVOConfig, AWaVOTrainer, targets
from awavo.dist.quantile import quantile_huber_loss
from awavo.utils.replay import Replay


def test_quantile_huber_and_gradient():
    pred = torch.tensor([[0., 2.]], requires_grad=True)
    y = torch.tensor([[1.]], requires_grad=True)
    loss = quantile_huber_loss(pred, y, torch.tensor([.25, .75]))
    assert loss.item() == pytest.approx(.125)
    loss.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([[-.125, .125]]))
    assert y.grad is None


def test_bellman_boundaries_and_gae():
    signal = np.array([[1, 4], [2, 5], [3, 6]])
    cfg = AWaVOConfig(gamma=.5, gae_lambda=1., horizon=2)
    v = np.ones_like(signal)
    z = np.full((3, 2, 2), 8.)
    adv, y, g = targets(signal, v, z, cfg)
    np.testing.assert_allclose(adv[:, 0], [1.75, 2.5, 2])
    np.testing.assert_allclose(g, [8])
    np.testing.assert_allclose(y[:, 0, 0], [4, 3.5, 3])
    np.testing.assert_allclose(y[:, 1, 1], [8.5, 8., 6.])


def test_rectification_uses_mean_and_one_violated_constraint():
    costs = torch.tensor([[0., 4.], [3., 1.]])
    assert active_constraint(costs, torch.tensor([1., 2.]), .5) is None
    assert active_constraint(costs, torch.tensor([1., 1.]), .4) == 1


def test_optimality_posterior_is_normalized_and_uses_quantiles():
    prior = torch.tensor([[.4, .6]]).log()
    z = torch.zeros(1, 2, 2, 2)
    torch.testing.assert_close(posterior_mass(prior, z, 1., 1.), prior.exp())
    z[0, 0, 0] = torch.tensor([4., 4.])
    assert posterior_mass(prior, z, 1., 1.)[0, 0] > .4
    z[0, 0, 1] = 1e5
    assert posterior_mass(prior, z, 1., 1.)[0, 0] < .01


def test_cubic_distance_is_shared_permutation_invariant_and_finite():
    x = torch.tensor([[[0.], [2.], [1.]]])
    q = torch.tensor([[.25, .25, .5]], requires_grad=True)
    p = torch.tensor([[0., .5, .5]])
    v = torch.tensor([[[1.], [-1.]]])
    assert sliced_w1(x, q, p, v).item() == pytest.approx(2.)
    assert sliced_w1(x.flip(1), p.flip(1), q.flip(1), v).item() == pytest.approx(2.)
    zero = sliced_w1(x, q, q.detach(), v)
    zero.backward()
    assert zero.item() == 0 and torch.isfinite(q.grad).all()


@pytest.mark.parametrize("continuous", [True, False])
def test_wvi_alone_updates_action_and_slice_heads(continuous):
    torch.manual_seed(4)
    tr = AWaVOTrainer(4, 3, continuous, [50, 50], AWaVOConfig())
    x = torch.randn(12, 4)
    params = tr.actor(x)
    actions, base, posterior, _ = tr.support(x, params)
    assert actions.abs().max() <= 1
    tr.transport(x, params, actions, base, posterior).backward()
    for head in [tr.actor.head, tr.actor.slice_head]:
        assert torch.isfinite(head.weight.grad).all()
        assert head.weight.grad.norm() > 0
    assert all(p.grad is None for p in tr.critic.parameters())


@pytest.mark.parametrize("continuous", [True, False])
def test_orpo_alone_updates_actor_and_critic(continuous):
    torch.manual_seed(0)
    tr = AWaVOTrainer(4, 2, continuous, [1., 1.], AWaVOConfig(wvi_coef=0., entropy=0.))
    old = [head.weight.detach().clone() for head in (tr.actor.head, tr.critic.net[-1])]
    x = np.random.default_rng(0).normal(size=(20, 4)).astype(np.float32)
    a = tr.act(x)
    signal = np.tile([1., 0., 1.], (20, 1)).astype(np.float32)
    assert tr.update([(x, a, signal)])["branch"] == "cost2"
    for before, head in zip(old, (tr.actor.head, tr.critic.net[-1])):
        assert not torch.equal(before, head.weight)


def test_replay_evicts_complete_batches():
    replay = Replay(5)
    replay.add(torch.ones(4, 3))
    replay.add(torch.zeros(2, 3))
    assert replay.rows == 2
    assert replay.sample(8, "cpu")[0].sum() == 0


@pytest.mark.parametrize("continuous", [False, True])
def test_eq8_through_critic_and_posterior_sampling(continuous):
    torch.manual_seed(3)
    tr = AWaVOTrainer(4, 2, continuous, [1.], AWaVOConfig(estimator="direct"))
    x = torch.randn(16, 4)
    params = tr.actor(x)
    actions, base, posterior, _ = tr.support(x, params)
    assert torch.allclose(posterior.sum(-1), torch.ones(16))
    value = tr.direct_objective(x, params, actions, None)
    value.mean().backward()
    assert tr.actor.head.weight.grad.norm() > 0
    assert all(p.grad is None for p in tr.critic.parameters())
    a = tr.act(x)
    signal = np.tile([1., 0.], (16, 1)).astype(np.float32)
    result = tr.update([(x.numpy(), a, signal)])
    assert result["branch"] == "reward"
    assert np.isfinite(result["wvi"])
    z = torch.tensor([[3., 1.]])
    assert tr.critic_loss(z, z.flip(1)).item() == 0
