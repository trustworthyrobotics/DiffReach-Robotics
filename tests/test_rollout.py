from itertools import product
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs.T_pushing.t_sim import get_t_comp_centers_w_com
from planning.T_pushing import plan_utils as pushing
from planning.quadrotor import plan_utils as quadrotor
from utils.T_pushing import detect_T_hole_interaction, hole_to_walls_aabbs


def full_corners(lo, hi):
    choices = jnp.array(list(product((False, True), repeat=lo.shape[-1])))
    return jnp.where(choices[:, None, :], hi[None, :, :], lo[None, :, :])


def assert_rewards_and_gradients(reward, oracle, inputs):
    expected = oracle(inputs)
    assert expected[0] != expected[1]
    np.testing.assert_allclose(reward(inputs), expected, rtol=2e-6, atol=2e-6)
    actual_grad = jax.jacrev(reward)(inputs)
    expected_grad = jax.jacrev(oracle)(inputs)
    assert sum(float(jnp.linalg.norm(grad)) for grad in expected_grad[1:3]) > 0
    for actual, expected in zip(actual_grad, expected_grad):
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("norm", [1, 2])
def test_quadrotor_reward_matches_full_state_corners(norm):
    obstacle = {
        "enable": True, "pos_list": [[0.0, 0.0, 0.0], [1.5, -1.0, 0.3]],
        "size_list": [3.0, 1.1], "inflate": 0.2, "norm": norm,
        "penalty": 2.3, "enforce_reach_steps": 1,
    }
    config = {"horizon": 2, "cost_norm": 2, "only_final_cost": False, "obstacle": obstacle}
    _, reward_fn, *_ = quadrotor.make_rollout_and_reward_fns(SimpleNamespace(Ds=6), config)
    reach = {"enable": True, "weight": 0.6, "clip": False, "collision_penalty": 1.7}
    positions = jnp.array([
        [[-1.4, 0.6, 0.4], [0.8, -0.2, 0.9], [0.4, 0.2, -0.7]],
        [[1.7, -0.6, 0.2], [-0.5, 0.4, -0.8], [0.3, 0.5, 0.6]],
    ])
    velocities = jnp.arange(18).reshape(2, 3, 3) / 19
    centers = jnp.concatenate([positions, velocities], axis=-1)
    inputs = (centers[:, 1:], centers - 0.18, centers + 0.29, jnp.array([0.7, 1.5]))
    target = jnp.array([0.2, -0.4, 1.3, 0.1, -0.2, 0.3])
    actions = jnp.zeros((2, 2, 3))
    obstacle_pos = jnp.array(obstacle["pos_list"])
    inflated_sizes = jnp.array(obstacle["size_list"]) * 1.2

    def reward(values):
        states, lo, hi, volume = values
        aux = {"r_lo": lo, "r_up": hi, "reach_vol": volume}
        return reward_fn(states, actions, reach, aux, target)["rewards"]

    def obstacle_cost(seq):
        distance = jnp.linalg.norm(seq[:, None, :3] - obstacle_pos, ord=norm, axis=-1)
        return jnp.maximum(inflated_sizes - distance, 0).sum()

    def candidate_reward(states, lo, hi, volume):
        # A single corner choice defines a whole trajectory in the quadrotor heuristic.
        corners = full_corners(lo[:2], hi[:2])
        corner_cost = jax.vmap(obstacle_cost)(corners).max()
        tracking = jnp.sum((states - target) ** 2, axis=-1) @ jnp.array([0.5, 1.5])
        return -(tracking + 0.6 * jnp.log1p(volume) + 2.3 * obstacle_cost(states) + 1.7 * corner_cost)

    assert_rewards_and_gradients(reward, lambda values: jax.vmap(candidate_reward)(*values), inputs)


@pytest.mark.parametrize("horizon", [1, 3])
def test_pushing_reward_matches_pose_corners(horizon):
    data = {"window_size": 10, "stem_size": (0.8, 1.8), "bar_size": (2.4, 0.6), "scale": 2.0}
    hole = {"enable": True, "center": [5, 10], "size": [3, 2], "enforce_reach_steps": 2}
    planning = {"horizon": horizon, "cost_norm": 2, "only_final_cost": False, "hole": hole}
    _, reward_fn, *_ = pushing.make_rollout_and_reward_fns(None, {"planning": planning, "data": data})
    reach = {"enable": True, "weight": 0.7, "loss_max": 0.6, "collision_penalty": 1.3}
    centers = jnp.array([
        [[0.98, 4.28, 0.27], [1.12, 4.49, -0.34], [3.83, 4.5, 0.57], [2.6, 4.72, 0.77]],
        [[3.91, 4.19, 0.48], [3.68, 4.36, 0.61], [1.20, 4.44, -0.42], [0.8, 4.63, 0.18]],
    ])[:, :horizon + 1]
    actions = jnp.zeros((2, horizon, 2))
    nominal = jnp.concatenate([centers[:, 1:], actions], axis=-1)
    inputs = (nominal, centers - 0.09, centers + 0.14, jnp.array([0.4, 2.1]))
    target = jnp.array([2.5, 4.8, 0.1])
    wall_centers, wall_halves = hole_to_walls_aabbs(hole["center"], hole["size"], data["window_size"])
    stem, bar = data["stem_size"], data["bar_size"]
    part_centers = jnp.array(get_t_comp_centers_w_com(stem, bar)) / data["scale"]
    part_halves = jnp.array([stem, bar]) / (2 * data["scale"])

    def reward(values):
        states, lo, hi, volume = values
        aux = {"r_lo": lo, "r_up": hi, "reach_vol": volume}
        return reward_fn(states, actions, reach, aux, target, jnp.zeros(2))["rewards"]

    def pose_margin(pose):
        _, margin = detect_T_hole_interaction(
            wall_centers / data["scale"], wall_halves / data["scale"],
            (part_centers + pose[:2])[None], part_halves,
            (pose[2] + jnp.array([0, jnp.pi / 2]))[None],
        )
        return margin[0]

    def candidate_reward(states, lo, hi, volume):
        corners = full_corners(lo[:3], hi[:3])
        # T-pushing maximizes the wall margin separately at each checked step.
        margin = jax.vmap(jax.vmap(pose_margin))(corners).max(axis=0).sum()
        weights = jnp.linspace(1, horizon + 1, horizon) / horizon
        tracking = jnp.sum((states[:, :3] - target) ** 2, axis=-1) @ weights
        return -(tracking + jnp.minimum(0.6, 0.7 * jnp.log1p(volume)) + 1.3 * margin)

    assert_rewards_and_gradients(reward, lambda values: jax.vmap(candidate_reward)(*values), inputs)


@pytest.mark.parametrize("task, ds, dx, du", [(pushing, 3, 5, 2), (quadrotor, 6, 6, 3)])
def test_rollout_uses_active_eps_and_splits(monkeypatch, task, ds, dx, du):
    def verify(lo, hi, n_total_steps, action_seq):
        # Translate every sub-box with its assigned action sequence.
        drift = action_seq[..., :1].cumsum(axis=2)
        drift = jnp.concatenate([jnp.zeros_like(drift[:, :, :1]), drift], axis=2)
        return None, lo[:, None, None, :] + drift, hi[:, None, None, :] + drift, None, None

    monkeypatch.setattr(task, "DT_Plan_Reach", lambda *args, **kwargs: SimpleNamespace(verify=verify))
    dyn = SimpleNamespace(Ds=ds, Dx=dx, Du=du, rollout=lambda states, _: states[:, None])
    base = {"enable": True, "eps": 0.12, "splits": {0: 2}, "splits_cfg": {0: 5}}
    refine = {"enable": True, "eps": 0.23, "splits_cfg": {1: 3}}
    planning = {
        "horizon": 1, "cost_norm": 1, "only_final_cost": True, "reach_in_obj": base,
        "refinement": {"enable": True, "reach_in_obj": refine},
    }
    state = jnp.arange(dx) / 10
    actions = jnp.zeros((2, 1, du)).at[:, 0, 0].set(jnp.array([0.1, -0.3]))

    def make_rollout():
        config = {"planning": planning, "data": {}} if task is pushing else planning
        return task.make_rollout_and_reward_fns(dyn, config)[0]

    def check(rollout, reach, eps, partitions):
        _, aux = rollout(state, actions, reach)
        centers = state + jnp.stack([jnp.zeros(2), actions[:, 0, 0]], axis=1)[..., None]
        half_width = jnp.pad(jnp.full(ds, eps), (0, dx - ds))
        np.testing.assert_allclose(aux["r_lo"][..., :dx], centers - half_width, atol=1e-7)
        np.testing.assert_allclose(aux["r_up"][..., :dx], centers + half_width, atol=1e-7)
        np.testing.assert_allclose(aux["reach_vol"], partitions * (dx + du), rtol=2e-6)

    rollout = make_rollout()
    check(rollout, base, 0.12, 2)
    check(rollout, refine, 0.23, 3)
    del refine["eps"]
    check(rollout, refine, 0.12, 3)
    planning["reach_in_obj"] = {"enable": False}
    check(make_rollout(), refine, 0.05, 3)
