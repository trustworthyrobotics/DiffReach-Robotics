import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection


import jax
import jax.numpy as jnp


def sample_vel_cmd_sequence(
    key: jax.Array,
    num_quads: int = 1,      # number of quadrotors
    dt: float = 0.2,         # command update period (s), e.g. 5 Hz
    n_steps: int = 50,       # number of command steps
    amax: jnp.ndarray | None = 1.0,  # (num_quads, 3,) max acceleration (m/s^2)
    v0: jnp.ndarray | None = None,   # (num_quads, 3,) initial velocity command
    v_bounds: jnp.ndarray | None = None,  # (num_quads, 2, 3): [[vx_min,...], [vx_max,...]]
    mode: str = "step_clip",
) -> jnp.ndarray:
    """
    Generate a random velocity-command sequence with bounded acceleration.

    Supported modes:
    - ``"post_clip"``: sample all delta-v values at once, integrate with ``cumsum``,
      then clip the full sequence to the velocity bounds afterward.
    - ``"step_clip"``: sample one delta-v per step, update the command recursively,
      and clip at each step. This matches the older dataset-generation behavior.
    """
    T = n_steps + 1
    if amax is None:
        amax = jnp.ones((num_quads, 3), dtype=jnp.float32)
    else:
        amax = jnp.asarray(amax, dtype=jnp.float32)
        assert amax.shape == (num_quads, 3)
    if v0 is None:
        v0 = jnp.zeros((num_quads, 3), dtype=jnp.float32)
    else:
        v0 = jnp.asarray(v0, dtype=jnp.float32)
        assert v0.shape == (num_quads, 3)
    if v_bounds is not None:
        v_bounds = jnp.asarray(v_bounds, dtype=jnp.float32)
        assert v_bounds.shape == (num_quads, 2, 3)

    dv_max = amax * dt

    if mode == "post_clip":
        dv = jax.random.uniform(
            key,
            (T - 1, num_quads, 3),
            minval=-dv_max[None],
            maxval=dv_max[None],
        )
        v_seq = v0[None, :] + jnp.cumsum(dv, axis=0)
        v_seq = jnp.concatenate([v0[None, :], v_seq], axis=0)
        if v_bounds is not None:
            v_seq = jnp.clip(v_seq, v_bounds[:, 0][None], v_bounds[:, 1][None])
        return v_seq

    if mode == "step_clip":
        keys = jax.random.split(key, T - 1)

        def step(v, step_key):
            _, subkey = jax.random.split(step_key)
            dv = jax.random.uniform(subkey, (num_quads, 3), minval=-dv_max, maxval=dv_max)
            v_next = v + dv
            if v_bounds is not None:
                v_next = jnp.clip(v_next, v_bounds[:, 0], v_bounds[:, 1])
            return v_next, v_next

        _, v_hist = jax.lax.scan(step, v0, keys)
        return jnp.concatenate([v0[None, :], v_hist], axis=0)

    raise ValueError(f"Unknown velocity sampling mode: {mode}")

def plot_quad_states_actions(state_seq, action_seq, dt, out_path):
    """Plots states and actions in a grid."""
    # state_seq: (T, 12 / 6)
    # action_seq: (T, 3 / 4)
    state_dim = state_seq.shape[1]
    assert state_dim == 12 or state_dim == 6, "State dimension must be 12 or 6."
    action_dim = action_seq.shape[1]
    time = np.arange(len(state_seq)) * dt
    if state_dim == 6:
        assert action_dim == 3, "Action dimension must be 3."
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        state_names = [
            "Pos X", "Pos Y", "Pos Z",
            "Vel X", "Vel Y", "Vel Z"
        ]
        action_names = ["Vel Cmd X", "Vel Cmd Y", "Vel Cmd Z"]
    else:
        assert action_dim == 3 or action_dim == 4, "Action dimension must be 3 or 4."
        if action_dim == 3:
            fig, axes = plt.subplots(5, 3, figsize=(15, 20))
        else:
            fig, axes = plt.subplots(5, 4, figsize=(20, 20))
        # state_names = [
        #     "Pos N", "Pos E", "Alt", "V Lon", "V Lat", "V Ver",
        #     "Roll", "Pitch", "Yaw", "Rate R", "Rate P", "Rate Y"
        # ]
        state_names = [
            "Pos X", "Pos Y", "Pos Z", "Vel X", "Vel Y", "Vel Z",
            "Roll", "Pitch", "Yaw", "Rate Roll", "Rate Pitch", "Rate Yaw"
        ]
        action_names = ["Thrust (u1)", "Roll (u2)", "Pitch (u3)", "Yaw (u4)"]

    fig.suptitle(f"Quadrotor Telemetry", fontsize=16)
    

    # Plot 12 States
    for i in range(state_dim):
        ax = axes[i // 3, i % 3]
        ax.plot(time, state_seq[:, i], label='Actual')
        ax.set_title(state_names[i])
        ax.grid(True)

    # Plot 3 Actions in the remaining slots
    for i in range(action_dim):
        ax = axes[-1, i]
        ax.step(time, action_seq[:, i], where='post', color='r')
        ax.set_title(action_names[i])
        ax.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(out_path)
    print(f"Telemetry plot saved to {out_path}")
    plt.close()


def plot_3d_trajectories(pose_seqs, num_quads, dt, out_path, targets=None, obs_config=None): 
    # pose_seqs: (T, num_quads, 3)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    def _obstacle_hit(pose_check, obs_pos, obs_size, norm):
        pose_check = np.asarray(pose_check).reshape(-1, 3)
        obs_pos = np.asarray(obs_pos).reshape(3)
        obs_size = float(obs_size)
        if norm == 1:
            dis = np.max(np.abs(pose_check - obs_pos[None, :]) - obs_size / 2.0, axis=1)
        else:
            dis = np.linalg.norm(pose_check - obs_pos[None, :], axis=1) - obs_size
        return np.any(dis < 0)
    
    num_steps = pose_seqs.shape[0]
    time_indices = np.linspace(0, num_steps * dt, num_steps)

    for q_id in range(num_quads):
        # Extract [x, y, z] trajectory
        traj = pose_seqs[:, q_id, :]  # (T, 3)
        
        # Create segments: [[p0, p1], [p1, p2], ..., [pn-1, pn]]
        points = traj.reshape(-1, 1, 3)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        
        # Create the collection with the rainbow colormap
        lc = Line3DCollection(segments, cmap='rainbow', linewidth=2)
        lc.set_array(time_indices) # Map colors to time
        
        line = ax.add_collection3d(lc)

        if targets is not None:
            target = targets[q_id]
            ax.scatter(target[0], target[1], target[2], marker='X', s=100, label=f'Target {q_id}', depthshade=True)

    if obs_config is not None and obs_config.get('enable', False):
        pos_list = obs_config.get('pos_list', [])
        size_list = obs_config.get('size_list', [])
        norm = obs_config.get('norm', 2)
        pose_check = pose_seqs.reshape(-1, 3)
        for obs_pos, obs_size in zip(pos_list, size_list):
            obs_color = 'red' if _obstacle_hit(pose_check, obs_pos, obs_size, norm) else 'gray'
            # draw a cube or sphere based on norm
            if norm == 1:
                # Draw cube
                r = [-obs_size/2, obs_size/2]
                X, Y = np.meshgrid(r, r)
                ax.plot_surface(X + obs_pos[0], Y + obs_pos[1], np.full_like(X, obs_pos[2] - obs_size/2), alpha=0.3, color=obs_color)  # Bottom
                ax.plot_surface(X + obs_pos[0], Y + obs_pos[1], np.full_like(X, obs_pos[2] + obs_size/2), alpha=0.3, color=obs_color)  # Top
                ax.plot_surface(X + obs_pos[0], np.full_like(X, obs_pos[1] - obs_size/2), Y + obs_pos[2], alpha=0.3, color=obs_color)  # Front
                ax.plot_surface(X + obs_pos[0], np.full_like(X, obs_pos[1] + obs_size/2), Y + obs_pos[2], alpha=0.3, color=obs_color)  # Back
                ax.plot_surface(np.full_like(X, obs_pos[0] - obs_size/2), X + obs_pos[1], Y + obs_pos[2], alpha=0.3, color=obs_color)  # Left
                ax.plot_surface(np.full_like(X, obs_pos[0] + obs_size/2), X + obs_pos[1], Y + obs_pos[2], alpha=0.3, color=obs_color)  # Right
            else:
                # Draw sphere
                u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
                x = obs_size * np.cos(u) * np.sin(v) + obs_pos[0]
                y = obs_size * np.sin(u) * np.sin(v) + obs_pos[1]
                z = obs_size * np.cos(v) + obs_pos[2]
                ax.plot_surface(x, y, z, color=obs_color, alpha=0.3)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # Add a colorbar to show time progression
    cbar = fig.colorbar(line, ax=ax, fraction=0.02, pad=0.1)
    cbar.set_label('Normalized Time')

    plt.savefig(out_path)
    print(f"3D trajectory plot saved to {out_path}")
    plt.close()
