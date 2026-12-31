from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training import losses_metrics as losses


def _bounds(lo, hi, steps, *, plan=False):
    # Only the first coordinate grows, linearly from its own initial width.
    t = jnp.arange(steps + 1)
    lower = jnp.broadcast_to(lo[:, None], (len(lo), len(t), lo.shape[1]))
    upper = jnp.broadcast_to(hi[:, None], lower.shape)
    upper = upper.at[:, :, 0].add((hi - lo)[:, :1] * t)
    if plan:
        lower, upper = lower[:, None], upper[:, None]
    # One quarter of the elementwise Picard checks fail.
    included = jnp.arange(steps * lo.size).reshape(2, steps // 2, *lo.shape) % 4 != 0
    return t, lower, upper, None, included


@pytest.mark.parametrize("quad,ref_act", [(False, False), (False, True), (True, False)])
def test_controller_partitions(monkeypatch, quad, ref_act):
    if quad:
        cls = losses.ReachabilityPenalty_quad
        model = SimpleNamespace(Dx=12, Du=4, Dv=3)
        X = jnp.arange(90.0).reshape(2, 3, 15)
        expected = X[:, :-1, 12:]
    else:
        cls = losses.ReachabilityPenalty
        model = SimpleNamespace(Dx=5, Ds=3, Du=2, abs_pose=True, ref_act=ref_act)
        X = jnp.arange(30.0).reshape(2, 3, 5)
        expected = X[:, [2, 2], :3]
    U = jnp.arange(4.0 * model.Du).reshape(2, 2, model.Du)
    if ref_act:
        expected = jnp.concatenate([expected, U.mean(1, keepdims=True).repeat(2, 1)], -1)
    layer = cls("ct_ctl", model.Dx, model.Du, {}, 100, ctl_frequency=50,
                reference_dim=expected.shape[-1])

    def verify(rhs, controller, lo, hi, n_total_steps, reference_seq):
        assert controller is model
        assert n_total_steps == 4
        ids = [0, 0, 1, 1]
        np.testing.assert_array_equal(reference_seq, expected[ids, :, :])
        centers = np.zeros((4, model.Dx + model.Du))
        centers[:, :model.Dx] = X[ids, 0, :model.Dx]
        centers[:, 0] += [-.5, .5] * 2
        radius = np.zeros_like(centers)
        radius[:, :12 if quad else 3] = 1
        radius[:, 0] = .5
        np.testing.assert_array_equal(lo, centers - radius)
        np.testing.assert_array_equal(hi, centers + radius)
        return _bounds(lo, hi, n_total_steps)

    monkeypatch.setattr(layer.reach_analyzer, "verify_w_model", verify)
    value, metrics = layer(model, X, U, 1., 2, jax.random.key(0), {0: 2})
    volume = model.Dx + model.Du + 2  # mean of growth over t=0,...,4
    assert metrics["reach_volume"] == volume
    assert metrics["picard_inclusion_rate"].shape == ()
    assert metrics["picard_inclusion_rate"] == pytest.approx(.75)
    assert value == pytest.approx(np.log(1 + volume))


@pytest.mark.parametrize("cls,mode,dx,du", [
    (losses.ReachabilityPenalty, "dt_dyn", 3, 2),
    (losses.ReachabilityPenalty, "ct_dyn", 3, 2),
    (losses.ReachabilityPenalty_quad, "dt_dyn", 6, 3),
])
def test_one_plan_per_partition(monkeypatch, cls, mode, dx, du):
    layer = cls(mode, dx, du, {}, 10)
    model = SimpleNamespace(Dx=dx, Ds=dx, Du=du, abs_pose=False)
    X = jnp.arange(9. * dx).reshape(3, 3, dx)
    U = jnp.arange(6. * du).reshape(3, 2, du)

    def verify(rhs, lo, hi, n_total_steps, action_seq):
        assert n_total_steps == 2
        # Recover example identity from an unsplit coordinate after subsampling.
        ids = ((lo[:, 1] + 1) // (3 * dx)).astype(int)
        assert len(np.unique(ids)) == 2
        np.testing.assert_array_equal(action_seq, U[ids, None])
        assert action_seq.shape == (6, 1, 2, du)
        return _bounds(lo, hi, n_total_steps, plan=True)

    monkeypatch.setattr(layer.reach_analyzer, "verify_w_model", verify)
    _, metrics = layer(model, X, U, 1., 2, jax.random.key(1), {0: 3})
    assert metrics["reach_volume"] == pytest.approx(dx + du + 1)
    if mode == "ct_dyn":
        assert metrics["picard_inclusion_rate"] == pytest.approx(.75)
    else:
        assert "picard_inclusion_rate" not in metrics


@pytest.mark.parametrize("cls", [losses.ReachabilityPenalty, losses.ReachabilityPenalty_quad])
@pytest.mark.parametrize("dyn,ctl", [(0, 1), (1, 0), (-2, -1), (1, 2), (5, 2), (np.inf, 2)])
def test_invalid_control_frequency(cls, dyn, ctl):
    with pytest.raises(ValueError, match="positive"):
        cls("ct_ctl", 3, 2, {}, dyn, ctl_frequency=ctl)


def test_jitted_reach_gradient():
    model = losses.Quad_Dynamics({"dt_state_dim": 6, "dt_action_dim": 3}, {"architecture": [4]})
    loss = losses.TotalLoss_quad("dt_dyn", 6, 3, {"mode": "volume", "splits": {0: 2}}, 5)
    X = jnp.arange(24.).reshape(2, 2, 6) * .01
    U = jnp.ones((2, 1, 3))

    def penalty(model, loss):
        return loss.reach_layer(model, X, U, .01, 2, jax.random.key(0), loss.reach_splits)[0]

    value, grad = jax.jit(jax.value_and_grad(penalty))(model, loss)
    assert jnp.isfinite(value)
    norm = sum(jnp.sum(g ** 2) for g in jax.tree.leaves(grad))
    assert jnp.isfinite(norm) and norm > 0
