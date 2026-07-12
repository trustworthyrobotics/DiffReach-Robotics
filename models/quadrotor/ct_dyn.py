import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax

Array = jnp.ndarray

# analytical continuous-time quadrotor dynamics
class Continuous_Quad_Dynamics(eqx.Module):
    Dx: int = eqx.field(static=True, default=12)
    Du: int = eqx.field(static=True, default=3)
    g: float = eqx.field(static=True)
    m: float = eqx.field(static=True)
    J_x: float = eqx.field(static=True)
    J_y: float = eqx.field(static=True)
    J_z: float = eqx.field(static=True)
    tau_phi: float = eqx.field(static=True)
    frequency: float = eqx.field(static=True)
    dt: Array = eqx.field(static=True)
    dt0: Array = eqx.field(static=True)
    stepsize_controller: diffrax.PIDController = eqx.field(static=True)

    def __init__(
        self,
        data_cfg: dict, 
        *args, **kwargs,
    ):
        self.Dx = data_cfg.get("ct_state_dim", 12)
        self.Du = data_cfg.get("ct_action_dim", 3)
        assert self.Dx == 12
        assert self.Du == 3 or self.Du == 4
        self.frequency = float(data_cfg.get("ct_frequency", 100))
        self.dt = 1 / self.frequency
        self.dt0 = self.dt / 5
        self.g = data_cfg.get("g", 9.81)
        self.m = data_cfg.get("m", 1.4)
        self.J_x = data_cfg.get("J_x", 0.054)
        self.J_y = data_cfg.get("J_y", 0.054)
        self.J_z = data_cfg.get("J_z", 0.104)
        self.tau_phi = data_cfg.get("tau_phi", 0.0)
        if data_cfg.get("ode_step_size_controller", "pid") == "const":
            self.stepsize_controller = diffrax.ConstantStepSize()
        else:
            self.stepsize_controller = diffrax.PIDController(rtol=1e-2, atol=1e-6)

    def dx(self, t, x, args):
        # State:
        # x1,x2,x3: world position
        # x4,x5,x6: world velocity
        # x7,x8,x9: roll/pitch/yaw (phi/theta/psi)
        # x10,x11,x12: body rates (p,q,r)
        x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12 = x

        # Input:
        # u1: thrust magnitude (hover near u1 = m*g)
        # u2,u3,u4: body torques
        if self.Du == 4:
            u1,u2,u3,u4 = args
        else:
            u1,u2,u3 = args
            u4 = 0.0  # no yaw control

        # roll/pitch/yaw
        c7, s7 = jnp.cos(x7), jnp.sin(x7)   # roll  (phi)
        c8, s8 = jnp.cos(x8), jnp.sin(x8)   # pitch (theta)
        c9, s9 = jnp.cos(x9), jnp.sin(x9)   # yaw   (psi)

        sec8 = 1.0 / c8  # same singularity as your current model

        g  = self.g
        m  = self.m
        Jx = self.J_x
        Jy = self.J_y
        Jz = self.J_z

        # 1) Position kinematics (world)
        dx1 = x4
        dx2 = x5
        dx3 = x6

        # 2) Translational dynamics (world)
        # b3 = R_WB * e3  (3rd column of body->world rotation for ZYX Euler)
        b3x = c7*s8*c9 + s7*s9
        b3y = c7*s8*s9 - s7*c9
        b3z = c7*c8

        # World acceleration: vdot = (u1/m) * b3 + [0,0,-g]
        dx4 = (u1 / m) * b3x
        dx5 = (u1 / m) * b3y
        dx6 = (u1 / m) * b3z - g

        # 3) Euler kinematics driven by body rates (keep same as your benchmark)
        # (x10,x11,x12) are p,q,r
        dx7 = x10 + (s7*(s8*sec8))*x11 + (c7*(s8*sec8))*x12
        dx8 = c7*x11 - s7*x12
        dx9 = (s7*sec8)*x11 + (c7*sec8)*x12

        # 4) Rigid-body rotational dynamics (same as your benchmark)
        dx10 = (Jy - Jz)/Jx * x11 * x12 + u2/Jx
        dx11 = (Jz - Jx)/Jy * x10 * x12 + u3/Jy
        dx12 = (Jx - Jy)/Jz * x10 * x11 + u4/Jz

        return jnp.array([dx1,dx2,dx3,dx4,dx5,dx6,dx7,dx8,dx9,dx10,dx11,dx12])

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


class Continuous_Multi_Quad_Dynamics(eqx.Module):
    n_quads: int = eqx.field(static=True, default=3)
    single_quad: Continuous_Quad_Dynamics
    single_Dx: int = eqx.field(static=True, default=12)
    single_Du: int = eqx.field(static=True, default=3)
    Dx: int = eqx.field(static=True, default=36)
    Du: int = eqx.field(static=True, default=9)
    frequency: float = eqx.field(static=True)
    dt: Array = eqx.field(static=True)
    dt0: Array = eqx.field(static=True)
    stepsize_controller: diffrax.PIDController = eqx.field(static=True)
    alpha: float = eqx.field(static=True, default=0.0)  # coupling strength
    beta: float = eqx.field(static=True, default=0.0)   # optional damping for stability

    def __init__(
        self,
        data_cfg: dict,
        *args, **kwargs,
    ):
        self.n_quads = int(data_cfg.get("n_quads", data_cfg.get("num_quads", 3)))
        if self.n_quads <= 0:
            raise ValueError(f"n_quads must be positive, got {self.n_quads}.")

        single_data_cfg = dict(data_cfg)

        total_state_dim = single_data_cfg.get("ct_state_dim", None)
        if total_state_dim is not None and total_state_dim != 12:
            if total_state_dim % self.n_quads != 0:
                raise ValueError(
                    f"ct_state_dim={total_state_dim} is not divisible by n_quads={self.n_quads}."
                )
            single_data_cfg["ct_state_dim"] = total_state_dim // self.n_quads

        total_action_dim = single_data_cfg.get("ct_action_dim", None)
        if total_action_dim is not None and total_action_dim not in (3, 4):
            if total_action_dim % self.n_quads != 0:
                raise ValueError(
                    f"ct_action_dim={total_action_dim} is not divisible by n_quads={self.n_quads}."
                )
            single_data_cfg["ct_action_dim"] = total_action_dim // self.n_quads

        self.single_quad = Continuous_Quad_Dynamics(single_data_cfg, *args, **kwargs)
        self.single_Dx = self.single_quad.Dx
        self.single_Du = self.single_quad.Du
        self.Dx = self.n_quads * self.single_Dx
        self.Du = self.n_quads * self.single_Du
        self.frequency = self.single_quad.frequency
        self.dt = self.single_quad.dt
        self.dt0 = self.single_quad.dt0
        self.stepsize_controller = self.single_quad.stepsize_controller
        self.alpha = float(data_cfg.get("coupling_alpha", 0.0))
        self.beta = float(data_cfg.get("coupling_beta", 0.0))

    def _reshape_state(self, x: Array) -> Array:
        return x.reshape(*x.shape[:-1], self.n_quads, self.single_Dx)

    def _reshape_action(self, u: Array) -> Array:
        return u.reshape(*u.shape[:-1], self.n_quads, self.single_Du)

    def dx(self, t, x, args):
        x_per_quad = self._reshape_state(x)      # (N, 12)
        u_per_quad = self._reshape_action(args)  # (N, Du)

        # Independent dynamics for each quad
        dx_per_quad = jax.vmap(
            lambda x_i, u_i: self.single_quad.dx(t, x_i, u_i)
        )(x_per_quad, u_per_quad)                # (N, 12)

        if getattr(self, "alpha", 0.0) > 0.0:
            # All-to-all spring coupling on translational acceleration
            pos = x_per_quad[:, 0:3]                 # (N, 3)
            vel = x_per_quad[:, 3:6]                 # (N, 3)

            pos_mean = jnp.mean(pos, axis=0, keepdims=True)   # (1, 3)
            coupling_pos = -self.alpha * self.n_quads * (pos - pos_mean)  # (N, 3)

            # Optional damping for better stability
            if getattr(self, "beta", 0.0) > 0.0:
                vel_mean = jnp.mean(vel, axis=0, keepdims=True)          # (1, 3)
                coupling_vel = -self.beta * (vel - vel_mean)             # (N, 3)
            else:
                coupling_vel = 0.0

            # Add coupling to translational acceleration dx4,dx5,dx6
            accel = dx_per_quad[:, 3:6] + coupling_pos + coupling_vel
            dx_per_quad = jnp.concatenate(
                [dx_per_quad[:, :3], accel, dx_per_quad[:, 6:]],
                axis=1,
            )

        return dx_per_quad.reshape(self.Dx)

    def forward(self, x: Array, u: Array, dt: Array=None) -> Array:
        x_per_quad = self._reshape_state(x)
        u_per_quad = self._reshape_action(u)
        batch_shape = x_per_quad.shape[:-2]

        x_flat = x_per_quad.reshape(-1, self.single_Dx)
        u_flat = u_per_quad.reshape(-1, self.single_Du)
        x_next_flat = self.single_quad.forward(x_flat, u_flat, dt=dt)
        return x_next_flat.reshape(*batch_shape, self.Dx)

    def forward_batchless(self, x: Array, u: Array, dt: Array=None) -> Array:
        x_per_quad = self._reshape_state(x)
        u_per_quad = self._reshape_action(u)
        x_next = jax.vmap(lambda x_i, u_i: self.single_quad.forward_batchless(x_i, u_i, dt))(x_per_quad, u_per_quad)
        return x_next.reshape(self.Dx)

    def rollout(self, x0: Array, U: Array) -> Array:
        batch_size, horizon = x0.shape[0], U.shape[1]
        x0_flat = self._reshape_state(x0).reshape(batch_size * self.n_quads, self.single_Dx)
        U_flat = self._reshape_action(U).transpose(0, 2, 1, 3).reshape(batch_size * self.n_quads, horizon, self.single_Du)
        x_seq_flat = self.single_quad.rollout(x0_flat, U_flat)
        x_seq = x_seq_flat.reshape(batch_size, self.n_quads, horizon, self.single_Dx).transpose(0, 2, 1, 3)
        return x_seq.reshape(batch_size, horizon, self.Dx)

    def forward_batchless_single_input(self, inp):
        x = inp[:self.Dx]
        u = inp[-self.Du:]
        return self.dx(0.0, x, u)

    __call__ = forward_batchless_single_input


class Continuous_Multi_Quad_Dynamics_2(eqx.Module):
    n_quads: int = eqx.field(static=True, default=3)
    single_quad: Continuous_Quad_Dynamics
    single_Dx: int = eqx.field(static=True, default=12)
    single_Du: int = eqx.field(static=True, default=3)
    Dx: int = eqx.field(static=True, default=36)
    Du: int = eqx.field(static=True, default=9)
    frequency: float = eqx.field(static=True)
    dt: Array = eqx.field(static=True)
    dt0: Array = eqx.field(static=True)
    stepsize_controller: diffrax.PIDController = eqx.field(static=True)

    def __init__(
        self,
        data_cfg: dict,
        *args, **kwargs,
    ):
        self.n_quads = int(data_cfg.get("n_quads", data_cfg.get("num_quads", 3)))
        if self.n_quads <= 0:
            raise ValueError(f"n_quads must be positive, got {self.n_quads}.")

        single_data_cfg = dict(data_cfg)

        total_state_dim = single_data_cfg.get("ct_state_dim", None)
        if total_state_dim is not None and total_state_dim != 12:
            if total_state_dim % self.n_quads != 0:
                raise ValueError(
                    f"ct_state_dim={total_state_dim} is not divisible by n_quads={self.n_quads}."
                )
            single_data_cfg["ct_state_dim"] = total_state_dim // self.n_quads

        total_action_dim = single_data_cfg.get("ct_action_dim", None)
        if total_action_dim is not None and total_action_dim not in (3, 4):
            if total_action_dim % self.n_quads != 0:
                raise ValueError(
                    f"ct_action_dim={total_action_dim} is not divisible by n_quads={self.n_quads}."
                )
            single_data_cfg["ct_action_dim"] = total_action_dim // self.n_quads

        self.single_quad = Continuous_Quad_Dynamics(single_data_cfg, *args, **kwargs)
        self.single_Dx = self.single_quad.Dx
        self.single_Du = self.single_quad.Du
        self.Dx = self.n_quads * self.single_Dx
        self.Du = self.n_quads * self.single_Du
        self.frequency = self.single_quad.frequency
        self.dt = self.single_quad.dt
        self.dt0 = self.single_quad.dt0
        self.stepsize_controller = self.single_quad.stepsize_controller

    def _state_slice(self, i: int) -> slice:
        start = i * self.single_Dx
        return slice(start, start + self.single_Dx)

    def _action_slice(self, i: int) -> slice:
        start = i * self.single_Du
        return slice(start, start + self.single_Du)

    def dx(self, t, x, args):
        dx_blocks = []
        for i in range(self.n_quads):
            x_i = x[self._state_slice(i)]
            u_i = args[self._action_slice(i)]
            dx_blocks.append(self.single_quad.dx(t, x_i, u_i))
        return jnp.concatenate(dx_blocks, axis=0)

    def forward(self, x: Array, u: Array, dt: Array=None) -> Array:
        return self.forward_batchless(x, u, dt)

    def forward_batchless(self, x: Array, u: Array, dt: Array=None) -> Array:
        if dt is None:
            dt = self.dt
        term = diffrax.ODETerm(self.dx)
        solver = diffrax.Tsit5()
        sol = diffrax.diffeqsolve(
            term,
            solver,
            t0=0,
            t1=dt,
            dt0=self.dt0,
            y0=x,
            args=u,
            stepsize_controller=self.stepsize_controller,
        )
        return sol.ys[-1]

    def rollout(self, x0: Array, U: Array) -> Array:
        def step(state, u):
            x_next = self.forward_batchless(state, u)
            return x_next, x_next

        _, x_seq = jax.lax.scan(step, x0, U)
        return x_seq

    def forward_batchless_single_input(self, inp):
        x = inp[:self.Dx]
        u = inp[-self.Du:]
        return self.dx(0.0, x, u)

    __call__ = forward_batchless_single_input
