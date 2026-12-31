import jax.numpy as jnp
import numpy as np

from models.quadrotor.ct_ctl import MLP_Controller
from models.quadrotor.dt_dyn import Quad_Dynamics


def test_standardized_dynamics_integrate_physical_velocity():
    stats = {"mean": jnp.arange(9.0), "std": jnp.arange(1., 10.)}
    model = Quad_Dynamics({"dt_state_dim": 6, "dt_action_dim": 3},
                          {"architecture": [4]}, stats=stats)
    # A state and command at their means yield zero network input.
    x = stats["mean"]
    next_vel = x[3:6] + stats["std"][3:6] * model.mlp(jnp.zeros(6))
    next_pos = x[:3] + 0.5 * (x[3:6] + next_vel) * model.dt
    np.testing.assert_allclose(model(x), jnp.concatenate([next_pos, next_vel]), rtol=1e-6)


def test_action_limits_are_in_physical_units():
    cfg = {"architecture": [4], "enforce_action_bounds": True, "scale_actions": True}
    stats = {"mean": jnp.full(18, 100.), "std": jnp.full(18, 2.)}
    model = MLP_Controller({}, cfg, stats=stats)
    action = model(stats["mean"][:15])
    lo, hi = model.action_bounds
    assert jnp.all((action >= lo) & (action <= hi))
