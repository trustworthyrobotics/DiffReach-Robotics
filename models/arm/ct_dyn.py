import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax

Array = jnp.ndarray

# analytical continuous-time acceleration-controlled arm dynamics
class Continuous_Arm_Dynamics(eqx.Module):
    Dx: int = eqx.field(static=True, default=24)
    Du: int = eqx.field(static=True, default=6)
    n_joints: int = eqx.field(static=True, default=6)
    joint_length: float = eqx.field(static=True, default=1.0)
    include_pos: bool = eqx.field(static=True, default=True)
    frequency: float = eqx.field(static=True)
    method: str = eqx.field(static=True, default="cumsum")  # "cumsum" or "explicit"
    dt: Array = eqx.field(static=True)
    dt0: Array = eqx.field(static=True)
    stepsize_controller: diffrax.PIDController = eqx.field(static=True)

    def __init__(
        self,
        data_cfg: dict, 
        *args, **kwargs,
    ):
        self.n_joints = 10
        self.include_pos = data_cfg.get("include_pos", True)
        if self.include_pos:
            self.Dx = 4 * self.n_joints  # joint angles, velocities, and link-end positions
        else:
            self.Dx = 2 * self.n_joints  # only joint angles and velocities
        self.Du = self.n_joints  # joint angular accelerations

        self.frequency = float(data_cfg.get("ct_frequency", 100))
        self.dt = 1 / self.frequency
        self.dt0 = self.dt / 5
        self.joint_length = data_cfg.get("joint_length", 0.1)
        
        self.method = data_cfg.get("method", "cumsum")
        if data_cfg.get("ode_step_size_controller", "const") == "const":
            self.stepsize_controller = diffrax.ConstantStepSize()
        else:
            self.stepsize_controller = diffrax.PIDController(rtol=1e-2, atol=1e-6)

    def forward_kinematics_cumsum(self, theta: Array) -> Array:
        cumulative_theta = jnp.cumsum(theta, axis=-1)
        pos_x = self.joint_length * jnp.cumsum(jnp.cos(cumulative_theta), axis=-1)
        pos_y = self.joint_length * jnp.cumsum(jnp.sin(cumulative_theta), axis=-1)
        return jnp.concatenate([pos_x, pos_y], axis=-1)

    def forward_kinematics_explicit(self, theta: Array) -> Array:
        if theta.shape[-1] != 6:
            raise ValueError("forward_kinematics_explicit assumes a 6-joint arm.")

        q1, q2, q3, q4, q5, q6 = [theta[..., i] for i in range(6)]
        L = self.joint_length

        th1 = q1; th2 = q1 + q2; th3 = q1 + q2 + q3; th4 = q1 + q2 + q3 + q4; th5 = q1 + q2 + q3 + q4 + q5; th6 = q1 + q2 + q3 + q4 + q5 + q6

        p1x = L * jnp.cos(th1); p2x = p1x + L * jnp.cos(th2); p3x = p2x + L * jnp.cos(th3); p4x = p3x + L * jnp.cos(th4); p5x = p4x + L * jnp.cos(th5); p6x = p5x + L * jnp.cos(th6)

        p1y = L * jnp.sin(th1); p2y = p1y + L * jnp.sin(th2); p3y = p2y + L * jnp.sin(th3); p4y = p3y + L * jnp.sin(th4); p5y = p4y + L * jnp.sin(th5); p6y = p5y + L * jnp.sin(th6)

        return jnp.stack([p1x, p2x, p3x, p4x, p5x, p6x, p1y, p2y, p3y, p4y, p5y, p6y,], axis=-1)

    def forward_kinematics_explicit_10joint(self, theta: Array) -> Array:
        if theta.shape[-1] != 10:
            raise ValueError("forward_kinematics_explicit_10joint assumes a 10-joint arm.")

        q1, q2, q3, q4, q5, q6, q7, q8, q9, q10 = [theta[..., i] for i in range(10)]
        L = self.joint_length

        th1 = q1; th2 = q1 + q2; th3 = q1 + q2 + q3; th4 = q1 + q2 + q3 + q4; th5 = q1 + q2 + q3 + q4 + q5; th6 = q1 + q2 + q3 + q4 + q5 + q6; th7 = q1 + q2 + q3 + q4 + q5 + q6 + q7; th8 = q1 + q2 + q3 + q4 + q5 + q6 + q7 + q8; th9 = q1 + q2 + q3 + q4 + q5 + q6 + q7 + q8 + q9; th10 = q1 + q2 + q3 + q4 + q5 + q6 + q7 + q8 + q9 + q10

        p1x = L * jnp.cos(th1); p2x = p1x + L * jnp.cos(th2); p3x = p2x + L * jnp.cos(th3); p4x = p3x + L * jnp.cos(th4); p5x = p4x + L * jnp.cos(th5); p6x = p5x + L * jnp.cos(th6); p7x = p6x + L * jnp.cos(th7); p8x = p7x + L * jnp.cos(th8); p9x = p8x + L * jnp.cos(th9); p10x = p9x + L * jnp.cos(th10)

        p1y = L * jnp.sin(th1); p2y = p1y + L * jnp.sin(th2); p3y = p2y + L * jnp.sin(th3); p4y = p3y + L * jnp.sin(th4); p5y = p4y + L * jnp.sin(th5); p6y = p5y + L * jnp.sin(th6); p7y = p6y + L * jnp.sin(th7); p8y = p7y + L * jnp.sin(th8); p9y = p8y + L * jnp.sin(th9); p10y = p9y + L * jnp.sin(th10)

        return jnp.stack([p1x, p2x, p3x, p4x, p5x, p6x, p7x, p8x, p9x, p10x, p1y, p2y, p3y, p4y, p5y, p6y, p7y, p8y, p9y, p10y], axis=-1)

    def forward_kinematics_explicit_1joint(self, theta: Array) -> Array:
        if theta.shape[-1] != 1:
            raise ValueError("forward_kinematics_explicit_1joint assumes a 1-joint arm.")

        q1 = theta[..., 0]
        p1x = self.joint_length * jnp.cos(q1)
        p1y = self.joint_length * jnp.sin(q1)
        return jnp.stack([p1x, p1y], axis=-1)

    def forward_kinematics(self, theta: Array) -> Array:
        if self.method == "cumsum":
            return self.forward_kinematics_cumsum(theta)
        if self.method == "explicit":
            return self.forward_kinematics_explicit(theta)
            return self.forward_kinematics_explicit_1joint(theta)
        raise ValueError(f"Unknown forward kinematics method: {self.method}")

    def augment_state_with_positions(self, x: Array) -> Array:
        if x.shape[-1] == self.Dx:
            return x
        if x.shape[-1] != 2 * self.n_joints:
            raise ValueError(
                f"Expected state with {2 * self.n_joints} or {self.Dx} dims, got {x.shape[-1]}."
            )
        theta = x[..., :self.n_joints]
        pos = self.forward_kinematics(theta)
        return jnp.concatenate([x, pos], axis=-1)

    def dx_cumsum(self, t, x, args):
        theta = x[:self.n_joints]
        omega = x[self.n_joints:2*self.n_joints]
        theta_dot = omega
        omega_dot = args
        if not self.include_pos:
            return jnp.concatenate([theta_dot, omega_dot], axis=-1)
        cumulative_theta = jnp.cumsum(theta)
        cumulative_omega = jnp.cumsum(omega)
        contrib_x = -self.joint_length * cumulative_omega * jnp.sin(cumulative_theta)
        contrib_y =  self.joint_length * cumulative_omega * jnp.cos(cumulative_theta)
        pos_x_dot = jnp.cumsum(contrib_x)
        pos_y_dot = jnp.cumsum(contrib_y)
        return jnp.concatenate([theta_dot, omega_dot, pos_x_dot, pos_y_dot], axis=-1)

    def dx_explicit(self, t, x, args) -> jnp.ndarray:
        """
        6-joint planar acceleration-controlled arm with augmented link-end states.

        State:
            x = [q1,q2,q3,q4,q5,q6,
                v1,v2,v3,v4,v5,v6,
                p1x,p2x,p3x,p4x,p5x,p6x,
                p1y,p2y,p3y,p4y,p5y,p6y]

        Input:
            u = [u1,u2,u3,u4,u5,u6] (joint angular accelerations)

        Returns
            dx with shape (24,)
        """
        q1, q2, q3, q4, q5, q6 = x[0:6]
        v1, v2, v3, v4, v5, v6 = x[6:12]

        u1, u2, u3, u4, u5, u6 = args
        L = self.joint_length

        # q dots
        dq1 = v1; dq2 = v2; dq3 = v3; dq4 = v4; dq5 = v5; dq6 = v6

        # v dots
        dv1 = u1; dv2 = u2; dv3 = u3; dv4 = u4; dv5 = u5; dv6 = u6

        if not self.include_pos:
            return jnp.stack([dq1, dq2, dq3, dq4, dq5, dq6, dv1, dv2, dv3, dv4, dv5, dv6], axis=0)
        
        # cumulative angles
        th1 = q1; th2 = q1 + q2; th3 = q1 + q2 + q3; th4 = q1 + q2 + q3 + q4; th5 = q1 + q2 + q3 + q4 + q5; th6 = q1 + q2 + q3 + q4 + q5 + q6

        # cumulative angular velocities
        w1 = v1; w2 = v1 + v2; w3 = v1 + v2 + v3; w4 = v1 + v2 + v3 + v4; w5 = v1 + v2 + v3 + v4 + v5; w6 = v1 + v2 + v3 + v4 + v5 + v6

        # position dots
        dp1x = -L * w1 * jnp.sin(th1); dp2x = dp1x - L * w2 * jnp.sin(th2); dp3x = dp2x - L * w3 * jnp.sin(th3); dp4x = dp3x - L * w4 * jnp.sin(th4); dp5x = dp4x - L * w5 * jnp.sin(th5); dp6x = dp5x - L * w6 * jnp.sin(th6)
        dp1y =  L * w1 * jnp.cos(th1); dp2y = dp1y + L * w2 * jnp.cos(th2); dp3y = dp2y + L * w3 * jnp.cos(th3); dp4y = dp3y + L * w4 * jnp.cos(th4); dp5y = dp4y + L * w5 * jnp.cos(th5); dp6y = dp5y + L * w6 * jnp.cos(th6)

        return jnp.stack([
            dq1, dq2, dq3, dq4, dq5, dq6,
            dv1, dv2, dv3, dv4, dv5, dv6,
            dp1x, dp2x, dp3x, dp4x, dp5x, dp6x,
            dp1y, dp2y, dp3y, dp4y, dp5y, dp6y
        ], axis=0)

    def dx_explicit_1joint(self, t, x, args) -> jnp.ndarray:
        q1 = x[0]
        v1 = x[1]
        u1 = args[0]

        dq1 = v1
        dv1 = u1

        if not self.include_pos:
            return jnp.stack([dq1, dv1], axis=0)

        dp1x = -self.joint_length * v1 * jnp.sin(q1)
        dp1y = self.joint_length * v1 * jnp.cos(q1)
        return jnp.stack([dq1, dv1, dp1x, dp1y], axis=0)

    def dx_explicit_10joint(self, t, x, args) -> jnp.ndarray:
        q1, q2, q3, q4, q5, q6, q7, q8, q9, q10 = x[0:10]
        v1, v2, v3, v4, v5, v6, v7, v8, v9, v10 = x[10:20]
        u1, u2, u3, u4, u5, u6, u7, u8, u9, u10 = args
        L = self.joint_length

        dq1 = v1; dq2 = v2; dq3 = v3; dq4 = v4; dq5 = v5; dq6 = v6; dq7 = v7; dq8 = v8; dq9 = v9; dq10 = v10
        dv1 = u1; dv2 = u2; dv3 = u3; dv4 = u4; dv5 = u5; dv6 = u6; dv7 = u7; dv8 = u8; dv9 = u9; dv10 = u10

        if not self.include_pos:
            return jnp.stack([dq1, dq2, dq3, dq4, dq5, dq6, dq7, dq8, dq9, dq10, dv1, dv2, dv3, dv4, dv5, dv6, dv7, dv8, dv9, dv10], axis=0)

        th1 = q1; th2 = q1 + q2; th3 = q1 + q2 + q3; th4 = q1 + q2 + q3 + q4; th5 = q1 + q2 + q3 + q4 + q5; th6 = q1 + q2 + q3 + q4 + q5 + q6; th7 = q1 + q2 + q3 + q4 + q5 + q6 + q7; th8 = q1 + q2 + q3 + q4 + q5 + q6 + q7 + q8; th9 = q1 + q2 + q3 + q4 + q5 + q6 + q7 + q8 + q9; th10 = q1 + q2 + q3 + q4 + q5 + q6 + q7 + q8 + q9 + q10
        w1 = v1; w2 = v1 + v2; w3 = v1 + v2 + v3; w4 = v1 + v2 + v3 + v4; w5 = v1 + v2 + v3 + v4 + v5; w6 = v1 + v2 + v3 + v4 + v5 + v6; w7 = v1 + v2 + v3 + v4 + v5 + v6 + v7; w8 = v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8; w9 = v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9; w10 = v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10

        dp1x = -L * w1 * jnp.sin(th1); dp2x = dp1x - L * w2 * jnp.sin(th2); dp3x = dp2x - L * w3 * jnp.sin(th3); dp4x = dp3x - L * w4 * jnp.sin(th4); dp5x = dp4x - L * w5 * jnp.sin(th5); dp6x = dp5x - L * w6 * jnp.sin(th6); dp7x = dp6x - L * w7 * jnp.sin(th7); dp8x = dp7x - L * w8 * jnp.sin(th8); dp9x = dp8x - L * w9 * jnp.sin(th9); dp10x = dp9x - L * w10 * jnp.sin(th10)
        dp1y = L * w1 * jnp.cos(th1); dp2y = dp1y + L * w2 * jnp.cos(th2); dp3y = dp2y + L * w3 * jnp.cos(th3); dp4y = dp3y + L * w4 * jnp.cos(th4); dp5y = dp4y + L * w5 * jnp.cos(th5); dp6y = dp5y + L * w6 * jnp.cos(th6); dp7y = dp6y + L * w7 * jnp.cos(th7); dp8y = dp7y + L * w8 * jnp.cos(th8); dp9y = dp8y + L * w9 * jnp.cos(th9); dp10y = dp9y + L * w10 * jnp.cos(th10)

        return jnp.stack([dq1, dq2, dq3, dq4, dq5, dq6, dq7, dq8, dq9, dq10, dv1, dv2, dv3, dv4, dv5, dv6, dv7, dv8, dv9, dv10, dp1x, dp2x, dp3x, dp4x, dp5x, dp6x, dp7x, dp8x, dp9x, dp10x, dp1y, dp2y, dp3y, dp4y, dp5y, dp6y, dp7y, dp8y, dp9y, dp10y], axis=0)

    def dx(self, t, x, args) -> jnp.ndarray:
        return self.dx_cumsum(t, x, args)
        return self.dx_explicit_1joint(t, x, args)

    def forward(self, x: Array, u: Array, dt: Array=None) -> Array:
        # x: (B,Dx), u: (B,Du)
        # One step forward prediction
        _step = jax.vmap(lambda x,u: self.forward_batchless(x, u, dt))
        return _step(x, u)

    def forward_batchless(self, x: Array, u: Array, dt: Array=None) -> Array:
        if dt is None:
            dt = self.dt
        # x: (Dx,), u: (Du,)
        term = diffrax.ODETerm(self.dx)
        solver = diffrax.Tsit5()
        ts = jnp.arange(0, dt + 1e-8, self.dt)
        sol = diffrax.diffeqsolve(term, solver, t0=0, t1=dt, dt0=self.dt0, y0=x, args=u, stepsize_controller=self.stepsize_controller, saveat=diffrax.SaveAt(ts=ts))
        return sol.ys

    def rollout(self, x0: Array, U: Array) -> Array:
        # x0: (B,Dx), U: (B,T,Du)
        # Use diffrax to integrate over the control frequency
        def step(state, u):
            x_next = self.forward_batchless(state, u)
            return x_next, x_next
            
        _, x_seq = jax.lax.scan(jax.vmap(step), x0, U.transpose(1,0,2))
        return x_seq.transpose(1,0,2)

    def forward_batchless_single_input(self, inp):
        x = inp[:self.Dx]
        u = inp[-self.Du:]
        return self.dx(0.0, x, u)
    
    __call__ = forward_batchless_single_input


class Continuous_Test_Dynamics(eqx.Module):
    Dx: int = eqx.field(static=True, default=1)
    Du: int = eqx.field(static=True, default=1)
    frequency: float = eqx.field(static=True)
    dt: Array = eqx.field(static=True)
    dt0: Array = eqx.field(static=True)
    stepsize_controller: diffrax.PIDController = eqx.field(static=True)

    def __init__(
        self,
        data_cfg: dict, 
        *args, **kwargs,
    ):
        self.Dx = data_cfg.get("ct_state_dim", 2)
        self.Du = data_cfg.get("ct_action_dim", 1)
        self.frequency = float(data_cfg.get("ct_frequency", 100))
        self.dt = 1 / self.frequency
        self.dt0 = self.dt / 5
        if data_cfg.get("ode_step_size_controller", "pid") == "const":
            self.stepsize_controller = diffrax.ConstantStepSize()
        else:
            self.stepsize_controller = diffrax.PIDController(rtol=1e-2, atol=1e-6)

    def dx(self, t, x, args):
        # x: (Dx,), u: (Du,)
        x0, x1 = x
        u1, = args
        dx0 = x1
        dx1 = u1
        return jnp.stack([dx0, dx1], axis=0)

    def forward(self, x: Array, u: Array, dt: Array=None) -> Array:
        # x: (B,Dx), u: (B,Du)
        # One step forward prediction
        _step = jax.vmap(lambda x,u: self.forward_batchless(x, u, dt))
        return _step(x, u)

    def forward_batchless(self, x: Array, u: Array, dt: Array=None) -> Array:
        if dt is None:
            dt = self.dt
        # x: (Dx,), u: (Du,)
        term = diffrax.ODETerm(self.dx)
        solver = diffrax.Tsit5()
        sol = diffrax.diffeqsolve(term, solver, t0=0, t1=dt, dt0=self.dt0, y0=x, args=u, stepsize_controller=self.stepsize_controller)
        return sol.ys[-1]

    def rollout(self, x0: Array, U: Array) -> Array:
        # x0: (B,Dx), U: (B,T,Du)
        # Use diffrax to integrate over the control frequency
        def step(state, u):
            x_next = self.forward_batchless(state, u)
            return x_next, x_next
            
        _, x_seq = jax.lax.scan(jax.vmap(step), x0, U.transpose(1,0,2))
        return x_seq.transpose(1,0,2)

    def forward_batchless_single_input(self, inp):
        x = inp[:self.Dx]
        u = inp[-self.Du:]
        return self.dx(0.0, x, u)
    
    __call__ = forward_batchless_single_input
