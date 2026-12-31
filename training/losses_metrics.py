# trainers/losses_metrics.py
from __future__ import annotations
import math
from typing import Optional, Dict, Union

import jax
import jax.numpy as jnp
import equinox as eqx

from utils.diffreach import CT_Ctl_Reach, CT_Plan_Reach, DT_Plan_Reach, calculate_volume, prepare_initial_set_v2

Array = jnp.ndarray

from models.T_pushing.dt_dyn import T_Dynamics
from models.T_pushing.ct_dyn import Continuous_T_Dynamics
from models.T_pushing.ct_ctl import T_controller
from models.quadrotor.dt_dyn import Quad_Dynamics
from models.quadrotor.ct_dyn import Continuous_Quad_Dynamics
from models.quadrotor.ct_ctl import MLP_Controller

# ----------------------------- utilities -----------------------------

def make_linear_step_weights(T: int, ub: float) -> Array:
    """
    Linearly increase per-step weights from 1.0 up to <= ub across T steps.
    Returns shape (T,).
    """
    if T == 1:
        return jnp.array([1.0], dtype=jnp.float32)
    w = 1.0 + (jnp.arange(T, dtype=jnp.float32) * (ub - 1.0) / (T - 1))
    return jnp.minimum(w, jnp.array(ub, dtype=jnp.float32))


# ------------------------------ losses -------------------------------
class MSELoss(eqx.Module):
    """Handles multi-step rollout prediction error."""
    def __call__(self, model: Union[T_Dynamics, Continuous_T_Dynamics], X, U, step_weights):
        x_tgt = X[:, 1:, :]
        # `rollout` abstracts over discrete and continuous-time models.
        x_pred = model.rollout(X[:, 0, :], U)
        err_sq = (x_pred - x_tgt)**2
        mse_t = jnp.mean(err_sq, axis=(0, 2))

        w = step_weights[:x_pred.shape[1]]
        w = w / jnp.sum(w)
        loss = jnp.sum(mse_t * w)

        return loss, {"mse": loss, "mse_per_step": mse_t}

def _steps_per_control(dyn_frequency, ctl_frequency):
    if not all(math.isfinite(f) and f > 0 for f in (dyn_frequency, ctl_frequency)):
        raise ValueError("Dynamics and control frequencies must be finite and positive")
    ratio = dyn_frequency / ctl_frequency
    if not math.isfinite(ratio) or ratio < 1 or not math.isclose(ratio, round(ratio), rel_tol=1e-12):
        raise ValueError("dyn_frequency / ctl_frequency must be a positive integer")
    return round(ratio)


def _verify_penalty(mode, analyzer, rhs, lo, hi, U, controller=None, references=None):
    # DiffReach flattens [example, split] in that order. Each partition
    # gets its example's entire sequence, with one plan per partition.
    partitions, dim = lo.shape
    repeats = partitions // U.shape[0]
    steps = U.shape[1]
    if mode == "ct_ctl":
        steps *= analyzer.n_steps_per_control
        _, lower, upper, _, included = analyzer.verify_w_model(
            rhs, controller, lo, hi, n_total_steps=steps,
            reference_seq=references.repeat(repeats, axis=0),
        )
    else:
        _, lower, upper, _, included = analyzer.verify_w_model(
            rhs, lo, hi, n_total_steps=steps,
            action_seq=U.repeat(repeats, axis=0)[:, None],
        )
        lower, upper = lower.squeeze(axis=1), upper.squeeze(axis=1)

    # Keep the initial box and every integration step in the same trajectory.
    expected = (partitions, steps + 1, dim)
    if lower.shape != expected or upper.shape != expected:
        raise ValueError(f"Expected reach bounds {expected}, got {lower.shape} and {upper.shape}")
    volume = calculate_volume(lower, upper, union_init=False, mode="sum") / partitions
    penalty = jnp.log(1 + volume)
    metrics = {"reach_volume": volume, "reach_penalty": penalty}
    if mode != "dt_dyn":
        metrics["picard_inclusion_rate"] = jnp.mean(included)
    return penalty, metrics


class ReachabilityPenalty(eqx.Module):
    """Computes a reachable-set volume penalty."""
    mode: str = eqx.field(static=True)
    reach_analyzer: Union[DT_Plan_Reach, CT_Plan_Reach, CT_Ctl_Reach] = eqx.field(static=True)
    ct_dyn: Optional[Continuous_T_Dynamics] = eqx.field(static=True, default=None)
    
    def __init__(self, mode, state_dim, action_dim, reach_cfg, dyn_frequency, *args, **kwargs):
        config = {"TRUNCATE_TO_AFFINE": reach_cfg.get("linear", False)}
        self.mode = mode
        if mode == 'dt_dyn':
            self.reach_analyzer = DT_Plan_Reach(None, state_dim=state_dim, action_dim=action_dim, nn_dyn=True, n_steps_per_plan=1, step_size=1, config=config)
        elif mode == 'ct_dyn':
            self.reach_analyzer = CT_Plan_Reach(None, state_dim=state_dim, action_dim=action_dim, nn_dyn=True, n_steps_per_plan=1, step_size=1/dyn_frequency, init_remainder=reach_cfg.get("init_remainder", 1e-1), frr_rounds=reach_cfg.get("frr_rounds", 5), frr_stop_ratio=reach_cfg.get("frr_stop_ratio", 0.95), sr_window_size=reach_cfg.get("sr_window_size", 100), config=config)
        elif mode == 'ct_ctl':
            self.ct_dyn = kwargs.get("ct_dyn", None)
            self.reach_analyzer = CT_Ctl_Reach(None, state_dim=state_dim, action_dim=action_dim, nn_dyn=True, controller=None, n_steps_per_control=_steps_per_control(dyn_frequency, kwargs.get("ctl_frequency", dyn_frequency)), step_size=1/dyn_frequency, init_remainder=reach_cfg.get("init_remainder", 1e-1), frr_rounds=reach_cfg.get("frr_rounds", 5), frr_stop_ratio=reach_cfg.get("frr_stop_ratio", 0.95), sr_window_size=reach_cfg.get("sr_window_size", 100), reference_dim=kwargs.get("reference_dim", 0), config=config)
        else:
            raise ValueError(f"Unknown mode for ReachabilityPenalty: {mode}")

    def __call__(self, model: Union[T_Dynamics, Continuous_T_Dynamics, T_controller], X, U, eps, reach_bs, key, splits_cfg):
        T_reach = U.shape[1]
        # Reachability is estimated on a random subset to keep the extra cost bounded.
        if X.shape[0] > reach_bs:
            perm = jax.random.permutation(key, X.shape[0])
            idxs = perm[:reach_bs]
            X = X[idxs]
            U = U[idxs]
        state_init = X[:, 0, :model.Ds]
        state_lo = state_init - eps
        state_up = state_init + eps

        if model.abs_pose:
            state_lo = jnp.concatenate([state_lo, X[:, 0, model.Ds:model.Dx]], axis=-1)
            state_up = jnp.concatenate([state_up, X[:, 0, model.Ds:model.Dx]], axis=-1)

        if self.mode == 'dt_dyn':
            def f_wrapper(x):
                state_next = model(x)
                action_next = x[-model.Du:]
                return jnp.concatenate([state_next, action_next], axis=-1)
        elif self.mode == 'ct_dyn':
            def f_wrapper(x):
                dx = model(x)
                du = jnp.zeros_like(x[-model.Du:])
                return jnp.concatenate([dx, du], axis=-1)
        elif self.mode == 'ct_ctl':
            def f_wrapper(x):
                dx = self.ct_dyn(x)
                du = jnp.zeros_like(x[-self.ct_dyn.Du:])
                return jnp.concatenate([dx, du], axis=-1)
        else:
            raise ValueError(f"Unknown mode for ReachabilityPenalty: {self.mode}")
        X_lo = jnp.concatenate([state_lo, jnp.zeros_like(U[:, 0, :])], axis=-1)
        X_up = jnp.concatenate([state_up, jnp.zeros_like(U[:, 0, :])], axis=-1)
        X_lo, X_up = prepare_initial_set_v2(X_lo, X_up, splits_cfg=splits_cfg)
        references = None
        if self.mode == 'ct_ctl':
            target = X[:, -1, :model.Ds]
            if model.ref_act:
                target = jnp.concatenate([target, U.mean(axis=1)], axis=-1)
            references = target[:, None, :].repeat(T_reach, axis=1)
        return _verify_penalty(
            self.mode, self.reach_analyzer, f_wrapper, X_lo, X_up, U, model, references
        )


class ReachabilityPenalty_quad(eqx.Module):
    """Computes a reachable-set volume penalty for the quadrotor setup."""
    mode: str = eqx.field(static=True)
    reach_analyzer: Union[DT_Plan_Reach, CT_Plan_Reach, CT_Ctl_Reach] = eqx.field(static=True)
    ct_dyn: Optional[Continuous_Quad_Dynamics] = eqx.field(static=True, default=None)
    
    def __init__(self, mode, state_dim, action_dim, reach_cfg, dyn_frequency, *args, **kwargs):
        config = {"TRUNCATE_TO_AFFINE": reach_cfg.get("linear", False)}
        self.mode = mode
        if mode == 'dt_dyn':
            self.reach_analyzer = DT_Plan_Reach(None, state_dim=state_dim, action_dim=action_dim, nn_dyn=True, n_steps_per_plan=1, step_size=1, config=config)
        elif mode == 'ct_dyn':
            raise NotImplementedError("Continuous-time dynamics model for quadrotor uses analytical model, not implemented here.")
        elif mode == 'ct_ctl':
            self.ct_dyn = kwargs.get("ct_dyn", None)
            self.reach_analyzer = CT_Ctl_Reach(None, state_dim=state_dim, action_dim=action_dim, nn_dyn=False, controller=None, n_steps_per_control=_steps_per_control(dyn_frequency, kwargs.get("ctl_frequency", dyn_frequency)), step_size=1/dyn_frequency, init_remainder=reach_cfg.get("init_remainder", 1e-1), frr_rounds=reach_cfg.get("frr_rounds", 5), frr_stop_ratio=reach_cfg.get("frr_stop_ratio", 0.95), sr_window_size=reach_cfg.get("sr_window_size", 100), reference_dim=kwargs.get("reference_dim", 0), config=config)
        else:
            raise ValueError(f"Unknown mode for ReachabilityPenalty: {mode}")

    def __call__(self, model: Union[Quad_Dynamics, MLP_Controller], X, U, eps, reach_bs, key, splits_cfg):
        # Reachability is estimated on a random subset to keep the extra cost bounded.
        if X.shape[0] > reach_bs:
            perm = jax.random.permutation(key, X.shape[0])
            idxs = perm[:reach_bs]
            X = X[idxs]
            U = U[idxs]
        state_init = X[:, 0, :model.Dx]
        state_lo = state_init - eps
        state_up = state_init + eps

        if self.mode == 'dt_dyn':
            def f_wrapper(x):
                state_next = model(x)
                action_next = x[-model.Du:]
                return jnp.concatenate([state_next, action_next], axis=-1)
        elif self.mode == 'ct_dyn':
            raise NotImplementedError("Continuous-time dynamics model for quadrotor uses analytical model, not implemented here.")
        elif self.mode == 'ct_ctl':
            def f_wrapper(x):
                dx = self.ct_dyn(x)
                du = jnp.zeros_like(x[-self.ct_dyn.Du:])
                return jnp.concatenate([dx, du], axis=-1)
        else:
            raise ValueError(f"Unknown mode for ReachabilityPenalty: {self.mode}")
        X_lo = jnp.concatenate([state_lo, jnp.zeros_like(U[:, 0, :])], axis=-1)
        X_up = jnp.concatenate([state_up, jnp.zeros_like(U[:, 0, :])], axis=-1)
        X_lo, X_up = prepare_initial_set_v2(X_lo, X_up, splits_cfg=splits_cfg)
        references = X[:, :-1, -model.Dv:] if self.mode == 'ct_ctl' else None
        return _verify_penalty(
            self.mode, self.reach_analyzer, f_wrapper, X_lo, X_up, U, model, references
        )


class TotalLoss(eqx.Module):
    mse_layer: MSELoss
    reach_layer: Optional[ReachabilityPenalty]
    
    # Reachability configuration.
    lam_reach: float
    reach_splits: Dict = eqx.field(static=True)

    def __init__(self, mode: str, state_dim: int, action_dim: int, reach_cfg: dict, dyn_frequency: float, *args, **kwargs):
        self.mse_layer = MSELoss()
        if reach_cfg.get("mode", "none") != "none":
            self.reach_layer = ReachabilityPenalty(mode, state_dim, action_dim, reach_cfg, dyn_frequency, *args, **kwargs)
        else:
            self.reach_layer = None
        self.lam_reach = reach_cfg.get("weight", 0.0)
        self.reach_splits = dict(reach_cfg.get("splits") or {})

    def __call__(self, model, X, U, enable_reach, key, step_weights, reach_eps=0.0, reach_bs=32):
        # Base training objective is rollout prediction error.
        l_mse, m_mse = self.mse_layer(model, X, U, step_weights=step_weights)
        total_loss = l_mse
        metrics = {**m_mse}

        if enable_reach:
            l_reach, m_reach = self.reach_layer(
                model, X, U, reach_eps, reach_bs,
                key, self.reach_splits
            )
            total_loss = total_loss + (self.lam_reach * l_reach)
            metrics.update(m_reach)
        return total_loss, metrics

class TotalLoss_quad(TotalLoss):
    reach_layer: Optional[ReachabilityPenalty_quad]

    def __init__(self, mode: str, state_dim: int, action_dim: int, reach_cfg: dict, dyn_frequency: float, *args, **kwargs):
        self.mse_layer = MSELoss()
        if reach_cfg.get("mode", "none") != "none":
            self.reach_layer = ReachabilityPenalty_quad(mode, state_dim, action_dim, reach_cfg, dyn_frequency, *args, **kwargs)
        else:
            self.reach_layer = None
        self.lam_reach = reach_cfg.get("weight", 0.0)
        self.reach_splits = dict(reach_cfg.get("splits") or {})

class MSELossCtl(eqx.Module):
    ct_dyn: Continuous_T_Dynamics = eqx.field(static=True)
    loss_mode: str = eqx.field(static=True, default="s")

    """Handles multi-step rollout control error."""
    def __call__(self, model: T_controller, X, U, step_weights):
        X_curr = X[:, 0, :]
        X_tgt = X[:, -1, :model.Ds]
        U_ref = U.mean(axis=1)

        def one_step_ctl_dyn(carry, _):
            X_curr = carry
            U_pred = model.forward(X_curr, X_tgt, U_ref)
            X_next = self.ct_dyn.forward(X_curr, U_pred)
            return X_next, (X_next, U_pred)

        T = U.shape[1]
        _, (X_preds, U_preds) = jax.lax.scan(one_step_ctl_dyn, X_curr, None, length=T)
        X_preds = X_preds.transpose(1, 0, 2)
        U_preds = U_preds.transpose(1, 0, 2)

        # Aggregate state-, action-, and terminal-tracking errors separately.
        mse_s = jnp.mean((X_preds - X[:, 1:, :])**2, axis=(0, 2))
        mse_u = jnp.mean((U_preds - U)**2, axis=(0, 2))
        mse_t = jnp.mean((X_preds[:, -1, :] - X[:, -1, :])**2, axis=(0, 1))


        w = step_weights[:T]
        w = w / jnp.sum(w)
        loss = 0
        if 's' in self.loss_mode:
            loss = loss + jnp.sum(mse_s * w)
        if 'u' in self.loss_mode:
            loss = loss + jnp.sum(mse_u * w)
        if 't' in self.loss_mode:
            loss = loss + mse_t

        return loss, {"mse": loss, "mse_s": mse_s.mean(), "mse_u": mse_u.mean(), "mse_t": mse_t}

class MSELossCtl_quad(eqx.Module):
    ct_dyn: Continuous_Quad_Dynamics = eqx.field(static=True)
    loss_mode: str = eqx.field(static=True, default="s")

    """Handles multi-step rollout control error."""
    def __call__(self, model: MLP_Controller, X, U, step_weights):
        v_cmds = X[:, :-1, -model.Dv:]
        X = X[:, :, :-model.Dv]

        X_curr = X[:, 0, :]

        def one_step_ctl_dyn(carry, xs):
            X_curr = carry
            v_cmd = xs
            U_pred = model.forward(X_curr, v_cmd)
            X_next = self.ct_dyn.forward(X_curr, U_pred, dt=model.dt)
            return X_next, (X_next, U_pred)

        T = U.shape[1]
        _, (X_preds, U_preds) = jax.lax.scan(one_step_ctl_dyn, X_curr, v_cmds.transpose(1, 0, 2), length=T)
        X_preds = X_preds.transpose(1, 0, 2)
        U_preds = U_preds.transpose(1, 0, 2)
        v_preds = X_preds[:, :, model.Dv: 2 * model.Dv]

        # Track both plant-state error and commanded-velocity tracking.
        mse_s = jnp.mean((X_preds - X[:, 1:, :])**2, axis=(0, 2))
        mse_t = jnp.mean((v_preds - v_cmds)**2, axis=(0, 2))
        mse_u = jnp.mean((U_preds - U)**2, axis=(0, 2))

        w = step_weights[:T]
        w = w / jnp.sum(w)
        loss = 0
        if 's' in self.loss_mode:
            loss = loss + jnp.sum(mse_s * w)
        if 't' in self.loss_mode:
            loss = loss + jnp.sum(mse_t * w)
        if 'u' in self.loss_mode:
            loss = loss + jnp.sum(mse_u * w)

        return loss, {"mse": loss, "mse_s": mse_s.mean(), "mse_t": mse_t.mean(), "mse_u": mse_u.mean()}


class TotalLossCtl(eqx.Module):
    mse_layer: MSELossCtl
    reach_layer: Optional[ReachabilityPenalty]
    
    # Reachability configuration.
    lam_reach: float
    reach_splits: Dict = eqx.field(static=True)

    def __init__(self, mode: str, state_dim: int, action_dim: int, reach_cfg: dict, dyn_frequency: float, ct_dyn: Continuous_T_Dynamics, *args, **kwargs):
        self.mse_layer = MSELossCtl(ct_dyn, loss_mode=kwargs.get("loss_mode", "s"))
        if reach_cfg.get("mode", "none") != "none":
            self.reach_layer = ReachabilityPenalty(mode, state_dim, action_dim, reach_cfg, dyn_frequency, ct_dyn=ct_dyn, *args, **kwargs)
        else:
            self.reach_layer = None
        self.lam_reach = reach_cfg.get("weight", 0.0)
        self.reach_splits = dict(reach_cfg.get("splits") or {})

    def __call__(self, model: T_controller, X, U, enable_reach, key, step_weights, reach_eps=0.0, reach_bs=32):
        # Controller training uses only the rollout loss unless reachability is enabled.
        l_mse, m_mse = self.mse_layer(model, X, U, step_weights=step_weights)
        total_loss = l_mse
        metrics = {**m_mse}

        if enable_reach:
            l_reach, m_reach = self.reach_layer(
                model, X, U, reach_eps, reach_bs,
                key, self.reach_splits
            )
            total_loss = total_loss + (self.lam_reach * l_reach)
            metrics.update(m_reach)
        return total_loss, metrics

class TotalLossCtl_quad(TotalLossCtl):
    mse_layer: MSELossCtl_quad
    reach_layer: Optional[ReachabilityPenalty_quad]

    def __init__(self, mode: str, state_dim: int, action_dim: int, reach_cfg: dict, dyn_frequency: float, ct_dyn: Continuous_Quad_Dynamics, *args, **kwargs):
        self.mse_layer = MSELossCtl_quad(ct_dyn, loss_mode=kwargs.get("loss_mode", "s"))
        if reach_cfg.get("mode", "none") != "none":
            self.reach_layer = ReachabilityPenalty_quad(mode, state_dim, action_dim, reach_cfg, dyn_frequency, ct_dyn=ct_dyn, *args, **kwargs)
        else:
            self.reach_layer = None
        self.lam_reach = reach_cfg.get("weight", 0.0)
        self.reach_splits = dict(reach_cfg.get("splits") or {})
