import jax.numpy as jnp
import numpy as np

from models.T_pushing.ct_ctl import T_controller
from models.T_pushing.ct_dyn import Continuous_T_Dynamics
from models.T_pushing.dt_dyn import T_Dynamics


def test_translating_keypoints_and_pusher_preserves_relative_predictions():
    data = dict(state_dim=4, action_dim=2)
    train = dict(architecture=[8], pred_mode="state", n_history=1, abs_pose=True)
    dynamics = T_Dynamics(data, train)
    ode = Continuous_T_Dynamics(data, train)
    controller = T_controller(data, train)
    x = jnp.array([1., 2., 3., 4., 0., 1.])
    shift = jnp.array([2., -1., 2., -1., 2., -1.])
    u = jnp.array([0.25, -0.5])
    target = 2 * x[:4]

    np.testing.assert_allclose(
        dynamics.forward_batchless(x + shift, u),
        dynamics.forward_batchless(x, u) + shift, atol=1e-6,
    )
    np.testing.assert_allclose(ode.dx(0, x + shift, u), ode.dx(0, x, u))
    np.testing.assert_allclose(
        controller.forward_batchless(x + shift, target + shift[:4]),
        controller.forward_batchless(x, target),
    )
