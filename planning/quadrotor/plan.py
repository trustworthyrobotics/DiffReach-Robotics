import os
import numpy as np
from pathlib import Path
import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
import jax
def _configure_jax_persistent_cache():
    cache_dir = Path("jax_cache") / "persistent_compilation_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_dir.resolve()))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update(
        "jax_persistent_cache_enable_xla_caches",
        "xla_gpu_per_fusion_autotune_cache_dir",
    )
    return cache_dir

_JAX_CACHE_DIR = _configure_jax_persistent_cache()

# jax.config.update('jax_platforms', 'cpu')
jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp
import equinox as eqx
import pickle
import time
import datetime

from envs.quadrotor.quad_sim import Quad_Sim_Ctl
from models.load import load_model
from models.quadrotor.dt_dyn import Quad_Dynamics
from models.quadrotor.ct_ctl import MLP_Controller, PID_Controller
from planning.planner import MPPIPlanner, CEMPlanner
from planning.quadrotor.plan_utils import generate_test_cases, make_rollout_and_reward_fns, plot_cost_stat, plot_planning_animation
from envs.quadrotor.helper import plot_3d_trajectories


@hydra.main(version_base=None, config_path=os.path.join(os.getcwd(), "configs"), config_name="quadrotor.yaml")
def main(config: DictConfig):
    # Resolve the model paths from the selected testing preset.
    if "testing" in config:
        testing_config = config["testing"]
        mode = testing_config.get("mode", "certified")
        model_config = testing_config[mode]
        with open_dict(config):
            config["test_models"] = model_config
    settings_config = config["settings"]
    task_name = settings_config["task_name"]
    data_config = config["data"]
    train_config = config["train_dt_dyn"]
    planning_config = config["planning"]
    verbose = planning_config.get("verbose", False)
    seed = settings_config["seed"]
    add_timestamp = settings_config.get("add_timestamp", False)
    num_test = planning_config["num_test"]
    init_pose_list, target_pose_list = generate_test_cases(seed, num_test)
    key = jax.random.PRNGKey(seed)

    dt_dyn_dir = config["test_models"]["dt_dyn_dir"]
    dt_dyn: Quad_Dynamics = load_model(model_dir=dt_dyn_dir, model_type="dt_dyn", mode="best", task_name=task_name)

    action_bound = planning_config["action_bound"]
    scale = float(data_config["scale"])
    assert scale == 1
    ct_state_dim, ct_action_dim = data_config["ct_state_dim"], data_config["ct_action_dim"]
    dt_state_dim, dt_action_dim = data_config["dt_state_dim"], data_config["dt_action_dim"]

    action_lower_lim = -action_bound * jnp.ones((dt_action_dim,)) / scale
    action_upper_lim = action_bound * jnp.ones((dt_action_dim,)) / scale

    max_steps = planning_config["max_steps"] + 1  # +1 to account for initial step
    horizon = planning_config["horizon"]
    n_act_step = planning_config["n_act_step"]

    enable_ctl = planning_config.get("enable_ctl", True)
    assert enable_ctl, "Only support closed-loop control with CT controller."
    ct_ctl_dir = config["test_models"]["ct_ctl_dir"]

    use_pid = planning_config.get("use_pid", False)
    out_dir = planning_config["out_path"]
    if add_timestamp:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(out_dir, timestamp)
    os.makedirs(out_dir, exist_ok=True)

    if use_pid:
        ct_ctl = PID_Controller(data_config)
    else:
        ct_ctl: MLP_Controller = load_model(model_dir=ct_ctl_dir, model_type="ct_ctl", mode="best", task_name=task_name)

    ctl_frequency = ct_ctl.frequency
    dyn_frequency = dt_dyn.frequency
    assert ctl_frequency % dyn_frequency == 0
    n_ctl_per_dyn = round(ctl_frequency / dyn_frequency)

    dist_config = planning_config.get("disturbance", {})
    noise_type = dist_config.get("type", "none")
    assert noise_type in {"none", "normal", "uniform"}, f"Unknown disturbance type: {noise_type}"
    noise_init = dist_config.get("init", 0.0)
    noise_inter = dist_config.get("inter", 0.0)
    per_act = dist_config.get("per_act", False)

    # Build the rollout/cost functions used by the trajectory optimizer.
    rollout_fn, reward_fn, step_cost_fn, step_cost_fn_np, obstacle_cost_fn, collision_check_fn = make_rollout_and_reward_fns(
        dt_dyn,
        planning_config,
    )
    planner_type = planning_config.get("planner", "mppi").lower()
    if planner_type == "mppi":
        planner = MPPIPlanner(config, rollout_fn, reward_fn, action_lower_lim, action_upper_lim)
    elif planner_type == "cem":
        planner = CEMPlanner(config, rollout_fn, reward_fn, action_lower_lim, action_upper_lim)
    else:
        raise ValueError(f"Unknown planner type: {planner_type}")

    # Warm up both planner branches so the first evaluated case does not pay compile cost.
    compile_start = time.time()
    jit_trajopt = eqx.filter_jit(planner.trajectory_optimization)
    jit_trajopt(key, jnp.zeros((dt_state_dim,)), jnp.zeros((horizon, dt_action_dim)), skip=False, target_state=jnp.zeros((dt_state_dim,)))
    jit_trajopt(key, jnp.zeros((dt_state_dim,)), jnp.zeros((horizon, dt_action_dim)), skip=True, target_state=jnp.zeros((dt_state_dim,)))
    compile_time = time.time() - compile_start
    print(f"JIT compilation time: {compile_time} seconds")

    cost_stat = []
    final_cost_stat = []
    collision_case_count = 0
    plan_time_stat = []
    for i in range(num_test):
        init_pose = init_pose_list[i]
        target_pose = target_pose_list[i]
        print(f"Test case {i}:")
        if verbose:
            print(f"  Init pose: {init_pose}")
            print(f"  Target pose: {target_pose}")

        target_state = target_pose[:dt_state_dim]
        scaled_target_state = target_state / scale
        scaled_target_state = jnp.array(scaled_target_state)
        env = Quad_Sim_Ctl(data_config, num_quads=1, init_poses=init_pose[None], target_poses=target_pose[None], controller=ct_ctl)
        env_dict = env.get_env_states()
        env_state = np.concatenate([env_dict["state"], jnp.zeros((1, dt_action_dim,)), env_dict["action"]], axis=-1).squeeze()

        # Alternate between planning in the learned DT model and executing in the CT simulator.
        planning_res_list = []
        step_cost_list = []
        gt_states = [env_state[None]]
        t = 0
        succeed = False
        had_collision = False
        while t < max_steps:
            env_dict = env.get_env_states()
            state_cur = jnp.array(env_dict["state"]).squeeze()[:dt_state_dim] / scale
            key = jax.random.PRNGKey(seed + t)

            key, subkey = jax.random.split(key)
            noise_param = noise_init
            if noise_type == "normal":
                noise = jax.random.normal(subkey, shape=(dt_state_dim,)) * noise_param
            elif noise_type == "uniform":
                noise = jax.random.uniform(subkey, shape=(dt_state_dim,), minval=-1.0, maxval=1.0) * noise_param
            else:
                noise = jnp.zeros((dt_state_dim,))
            state_cur = state_cur.at[0:dt_state_dim].add(noise)

            # Replan from the current observed state.
            init_act_seq = jnp.zeros((horizon, dt_action_dim))
            key, subkey = jax.random.split(key)
            start_plan_time = time.time()
            planning_res = jit_trajopt(subkey, state_cur, init_act_seq, skip=succeed, target_state=scaled_target_state)
            plan_time_stat.append(time.time() - start_plan_time)
            scaled_act_seq = planning_res["act_seq"]
            scaled_state_seq = planning_res["state_seq"]
            act_seq = scaled_act_seq * scale  # (horizon, action_dim)
            scaled_state_seq = jnp.concatenate([state_cur[None, :], scaled_state_seq], axis=0)
            state_seq = scaled_state_seq * scale

            res = {
                "time_step": t,
                "act_seq": act_seq,
                "state_seq": state_seq,
                "planning_res": planning_res,
                "target_state": target_state,
            }
            if verbose:
                print(f"reach vol: {planning_res['aux']['eval_out']['reach_aux'].get('reach_vol', None)}")
            planning_res_list.append(res)
            
            # Execute n_act_step planned actions.
            for step in range(n_act_step):
                v_cmd = scaled_act_seq[step, :]
                sub_env_states = []

                if (not succeed) and per_act:
                    # apply disturbance
                    key, subkey = jax.random.split(key)
                    noise_param = noise_inter
                    if noise_type == "normal":
                        noise = jax.random.normal(subkey, shape=(ct_state_dim,)) * noise_param
                    elif noise_type == "uniform":
                        noise = jax.random.uniform(subkey, shape=(ct_state_dim,), minval=-1.0, maxval=1.0) * noise_param
                    else:
                        noise = jnp.zeros((ct_state_dim,))

                    env.force_update(noise[:ct_state_dim][None])

                # Apply each DT command through the higher-rate controller/simulator loop.
                for ctl_step in range(n_ctl_per_dyn):
                    if (not succeed) and (not per_act):
                        # apply disturbance
                        key, subkey = jax.random.split(key)
                        noise_param = noise_inter
                        if noise_type == "normal":
                            noise = jax.random.normal(subkey, shape=(ct_state_dim,)) * noise_param
                        elif noise_type == "uniform":
                            noise = jax.random.uniform(subkey, shape=(ct_state_dim,), minval=-1.0, maxval=1.0) * noise_param
                        else:
                            noise = jnp.zeros((ct_state_dim,))

                        env.force_update(noise[:dt_state_dim][None] * scale)

                    next_action = v_cmd[None]
                    env_dict = env.update(next_action, n_sim_time=1/ctl_frequency)
                    env_state = np.concatenate([env_dict["state"], next_action, env_dict["action"]], axis=-1).squeeze()

                    if verbose:
                        print(f"   controller action: {next_action}")
                    if collision_check_fn(env_state[None, None, :dt_state_dim]) > 0:
                        had_collision = True
                        if verbose:
                            print(f"Collision detected at step {t}, ctl_step {ctl_step}")

                    sub_env_states.append(env_state)
                env_state = np.array(sub_env_states)
                step_cost = step_cost_fn_np(env_state[-1][:dt_state_dim], target_state)

                t += 1
                gt_states.append(env_state)
                if verbose:
                    print(env_state[-1][:dt_state_dim])
                    print(f"   step {t} cost: {step_cost:.4f}, action: {env_dict['action']}")
                step_cost_list.append(step_cost)
                if (not succeed) and (step_cost < 1) and (not had_collision):
                    print(f"Task succeeded at step {t} with step cost {step_cost:.4f}")
                    succeed = True
                if t >= max_steps:
                    break

        cost_stat.append(step_cost_list)
        final_cost_stat.append(step_cost_list[-1])
        if had_collision:
            collision_case_count += 1
        print(f"final cost: {step_cost_list[-1]:.4f}, collision: {had_collision}")

        env.close()
        # Save and visualize planning traces and executed trajectories.
        planning_res_path = os.path.join(out_dir, f"planning_res_{i:04d}.pkl")
        with open(planning_res_path, "wb") as f:
            pickle.dump(planning_res_list, f)
        gt_states_path = os.path.join(out_dir, f"gt_states_{i:04d}.pkl")
        with open(gt_states_path, "wb") as f:
            pickle.dump(gt_states, f)

        X_gt = jnp.concatenate(gt_states, axis=0)[:, None]
        plot_3d_trajectories(X_gt[:, :, :3], num_quads=1, dt=ct_ctl.dt, out_path=os.path.join(out_dir, f"gt_trajectories_{i:04d}.png"), targets=target_pose[None, :3], obs_config=planning_config.get("obstacle", None))

        act_seqs = np.array([d["act_seq"] for d in planning_res_list])
        state_seqs = np.array([d["state_seq"] for d in planning_res_list])[..., :dt_state_dim]
        plot_planning_animation(state_seqs[None, :, :, :3], dt_dyn.dt, os.path.join(out_dir, f"plan_vis_{i:04d}.gif"), targets=target_pose[None, :3], obs_config=planning_config.get("obstacle", None))
        reach_config = planning_config.get("reach_in_obj", {})
        refine_config = planning_config.get("refinement", {})
        reach_refine_config = refine_config.get("reach_in_obj", {})
        enable_reach = reach_config.get("enable", False) or (refine_config.get('enable', False) and reach_refine_config.get("enable", False))
        if enable_reach:
            r_lo_seqs = np.array([d['planning_res']['aux']['eval_out']['reach_aux']['r_lo'] for d in planning_res_list]).reshape((*state_seqs.shape[:2], -1))[..., :dt_state_dim]
            r_up_seqs = np.array([d['planning_res']['aux']['eval_out']['reach_aux']['r_up'] for d in planning_res_list]).reshape((*state_seqs.shape[:2], -1))[..., :dt_state_dim]
            reach_vols = np.array([d['planning_res']['aux']['eval_out']['reach_aux']['reach_vol'] for d in planning_res_list])
            # print(f"Avg reach vol: {reach_vols.mean():.4f}, max reach vol: {reach_vols.max():.4f}")
            plot_planning_animation(state_seqs[None, :, :, :3], dt_dyn.dt, os.path.join(out_dir, f"plan_reach_vis_{i:04d}.gif"), targets=target_pose[None, :3], r_lo_seqs=r_lo_seqs[None, :, :, :3], r_up_seqs=r_up_seqs[None, :, :, :3], obs_config=planning_config.get("obstacle", None))

    # Report and save aggregate metrics across all test cases.
    cost_stat = np.array(cost_stat)  # (num_test, max_steps)
    plot_cost_stat(cost_stat, os.path.join(out_dir, "step_costs.png"))
    final_cost_stat = np.array(final_cost_stat)
    avg_final_cost = np.mean(final_cost_stat)
    print(f"Average final cost over {num_test} test cases: {avg_final_cost:.4f}")
    print(f"Collision rate: {collision_case_count}/{num_test}")

    plan_time_stat = np.array(plan_time_stat)
    avg_plan_time = np.mean(plan_time_stat)
    print(f"Average planning time per step over {num_test} test cases: {avg_plan_time:.4f} seconds")

    stats = {
        "cost_stat": cost_stat,
        "collision_case_count": collision_case_count,
        "collision_rate": collision_case_count / num_test,
        "plan_time_stat": plan_time_stat,
        "jit_compile_time": compile_time,
    }
    stats_path = os.path.join(out_dir, "planning_stats.pkl")
    with open(stats_path, "wb") as f:
        pickle.dump(stats, f)

    # copy config file to out_dir
    with open(os.path.join(out_dir, "planning_config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(config, resolve=True))

    return

if __name__ == "__main__":
    main()
