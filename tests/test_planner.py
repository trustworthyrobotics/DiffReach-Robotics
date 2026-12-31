"""Deterministic synthetic rollouts for both sampling planners."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from planning.planner import CEMPlanner, MPPIPlanner


LIMIT = jnp.array([1.0, 2.0])
STATE = jnp.array([0.25, -0.25])
INIT = jnp.zeros((2, 2))
KEY = jax.random.PRNGKey(1)


def rollout(state, actions, config):
    return state + actions, {}


def evaluate(states, actions, config, aux, target):
    return {"rewards": -config["weight"] * jnp.square(states - target).sum(axis=(1, 2))}


def planner(cls, *, full=False, minimum=2, jitter=1e-6, refine=None, **options):
    config = dict(
        action_dim=2, horizon=2, n_sample=6, n_update_iter=3,
        reach_in_obj={"weight": 1.0},
        refinement=dict(
            enable=refine is not None, n_iter=refine or 0, lr=0.05, reach_in_obj={"weight": 2.0}
        ),
        mppi=dict(reward_weight=0.5, noise_level=3.0, noise_decay=0.8),
        cem=dict(elite_ratio=0.05, min_n_elites=minimum, use_full_cov=full, cov_jitter=jitter),
    )
    config.update(options)
    return cls({"planning": config}, rollout, evaluate, -LIMIT, LIMIT)


def check_result(out, target, weight=1.0):
    actions = out["act_seq"]
    assert actions.shape == INIT.shape
    assert jnp.all(jnp.abs(actions) <= LIMIT)
    states = STATE + actions
    reward = -weight * jnp.square(states - target).sum()
    assert out["reward"].shape == ()
    np.testing.assert_allclose(out["state_seq"], states, atol=1e-6)
    np.testing.assert_allclose(out["reward"], reward, atol=1e-5)
    np.testing.assert_allclose(out["aux"]["model_out"], states[None], atol=1e-6)
    np.testing.assert_allclose(out["aux"]["eval_out"]["rewards"], reward[None], atol=1e-5)


@pytest.mark.parametrize("cls,full", [(MPPIPlanner, False), (CEMPlanner, False), (CEMPlanner, True)])
def test_jitted_plan_repeats_and_advances_key(cls, full):
    p = planner(cls, full=full, use_last=False, reject_bad=True)
    plan = eqx.filter_jit(p.plan)
    target = jnp.array([0.6, -1.2])
    key, out = plan(KEY, STATE, INIT, target=target)
    jax.tree.map(np.testing.assert_array_equal, (key, out), plan(KEY, STATE, INIT, target=target))
    expected = KEY
    for _ in range(p.n_update_iter):
        expected = jax.random.split(expected)[1 if cls is MPPIPlanner else 0]
    np.testing.assert_array_equal(key, expected)
    check_result(out, target)
    logs = {"iter_reward_max", "iter_reward_mean"}
    if cls is CEMPlanner:
        logs.add("iter_elite_reward_mean")
        assert out["reward"] >= out["iter_reward_max"].max() - 1e-5
    else:
        assert jnp.all(jnp.diff(out["iter_reward_max"]) >= 0)
        np.testing.assert_allclose(out["reward"], out["iter_reward_max"].max(), atol=1e-5)
    assert set(out) == logs | {"act_seq", "state_seq", "reward", "aux"}
    for name in logs:
        assert out[name].shape == (p.n_update_iter,)
        assert jnp.isfinite(out[name]).all()


def test_mppi_last_is_weighted_mean_of_clipped_samples():
    p = planner(MPPIPlanner, n_update_iter=1)
    _, samples = p._sample_action_sequences_default(KEY, INIT, p.noise_level)
    assert jnp.all(jnp.abs(samples) <= LIMIT)
    assert jnp.any(jnp.abs(samples) == LIMIT)
    weights = jax.nn.softmax(-p.reward_weight * jnp.square(samples).sum((1, 2)))
    out = p.trajectory_optimization(KEY, STATE, INIT, target=STATE)
    expected = jnp.einsum("b,bhd->hd", weights, samples)
    np.testing.assert_allclose(out["act_seq"], expected, atol=1e-6)
    check_result(out, STATE)


class FixedCEM(CEMPlanner):
    def _sample_gaussian(self, key, mean, cov, n):
        draws = jnp.array([[4., 0.], [0., 0.], [-3., 0.]])
        return key, jnp.tile(draws, (1, self.horizon))


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("minimum,last,goal,expected", [
    (2, True, 1., 0.5),    # mean of clipped elites 1 and 0
    (2, False, 1., 1.),    # tracked sample beats the mean
    (2, False, 0.5, 0.5),  # mean beats both samples
    (0, True, 1., 1.),     # rounded count of zero still selects one
    (10, True, 1., 0.),    # use all three bounded rows
])
def test_cem_elites_and_selection(full, minimum, last, goal, expected):
    p = planner(FixedCEM, full=full, minimum=minimum, use_last=last, n_sample=3, n_update_iter=1)
    target = STATE + jnp.array([goal, 0.])
    out = p.trajectory_optimization(KEY, STATE, INIT, target=target)
    np.testing.assert_allclose(out["act_seq"], [[expected, 0.]] * 2, atol=1e-6)
    scores = -2 * np.square(np.array([1., 0., -1.]) - goal)
    np.testing.assert_allclose(out["iter_elite_reward_mean"], [scores[:max(1, minimum)].mean()])
    check_result(out, target)


@pytest.mark.parametrize("full", [False, True])
def test_cem_time_major_variance_and_single_elite(full):
    p = planner(CEMPlanner, full=full, n_sample=1, jitter=0.)
    _, cov = p._init_mean_cov(INIT)
    variance = np.array([1., 4., 1., 4.])
    np.testing.assert_array_equal(cov, np.diag(variance) if full else variance)
    out = p.trajectory_optimization(KEY, STATE, INIT, target=STATE)
    assert jnp.isfinite(out["iter_reward_mean"]).all()
    check_result(out, STATE)


@pytest.mark.parametrize("cls", [MPPIPlanner, CEMPlanner])
def test_zero_refinement_steps_still_use_final_objective(cls):
    p = planner(cls, refine=0, n_update_iter=1)
    _, out = p.plan(KEY, STATE, INIT, target=STATE)
    check_result(out, STATE, weight=2.)


@pytest.mark.parametrize("cls", [MPPIPlanner, CEMPlanner])
def test_skip_and_projected_refinement(cls):
    target = STATE + jnp.array([1.5, 0.9])
    initial = jnp.array([[1.2, 0.], [0., 0.]])
    p = planner(cls, refine=3, n_update_iter=0)
    skipped = eqx.filter_jit(p.trajectory_optimization)(KEY, STATE, initial, skip=True, target=target)
    assert set(skipped) == {"act_seq", "state_seq", "reward", "aux"}
    np.testing.assert_array_equal(skipped["act_seq"], jnp.clip(initial, -LIMIT, LIMIT))
    check_result(skipped, target, weight=2.)

    def optimize(actions):
        out = p.trajectory_optimization(KEY, STATE, actions, target=target)
        return out["reward"], out

    (reward, out), grad = jax.jit(jax.value_and_grad(optimize, has_aux=True))(initial)
    assert reward > skipped["reward"]
    assert jnp.all(jnp.isfinite(grad)) and jnp.any(grad != 0)
    check_result(out, target, weight=2.)
