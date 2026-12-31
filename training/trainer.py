# trainers/trainer.py
from __future__ import annotations
from collections.abc import Sized
from typing import Dict, Optional

import jax
import jax.numpy as jnp
import equinox as eqx
import optax
import numpy as np
from training.losses_metrics import make_linear_step_weights

from utils.logging import Logger


class _MetricMeans:
    def __init__(self):
        self.sums = {}
        self.counts = {}

    def add(self, metrics, batch_size):
        # Optional diagnostics use only the examples in batches that reported them.
        for name, value in metrics.items():
            self.sums[name] = self.sums.get(name, 0) + batch_size * np.asarray(value, dtype=np.float64)
            self.counts[name] = self.counts.get(name, 0) + batch_size

    def mean(self, loader_name):
        if not self.counts:
            raise ValueError(f"{loader_name} loader is empty")
        return {name: total / self.counts[name] for name, total in self.sums.items()}


def _log_fields(prefix, metrics):
    return {f"{prefix}/{name}": np.asarray(value).tolist() for name, value in metrics.items()}


class Trainer:
    """
    Owns the optimization loop, scheduling, evaluation, and checkpoints.
    Logging is optional and does not affect training behavior.
    """

    def __init__(
        self,
        *,
        model,
        train_loader,
        val_loader,
        save_fn,                # callable(path_base, model, opt_state, step, cfg)
        cfg_full: Dict,
        seed: int = 0,
        logger: Optional[Logger] = None,
        loss_fn = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        train_mode = cfg_full["settings"].get("train_mode", "dt_dyn")
        assert train_mode in {"dt_dyn", "ct_dyn", "ct_ctl"}, f"Unknown train_mode: {train_mode}"
        self.cfg = cfg_full[f"train_{train_mode}"]
        self.out_dir = self.cfg["out_dir"]
        self.save_fn = save_fn
        self.cfg_full = cfg_full
        self.key = jax.random.PRNGKey(seed)

        self.logger = logger
        wandb_cfg = self.cfg.get("wandb", {})
        self._log_every = int(wandb_cfg.get("log_every", 1)) if logger is not None else 1
        assert self._log_every > 0
        self._save_ckpts_to_wandb = (
            logger is not None and wandb_cfg.get("enabled", False) and wandb_cfg.get("save_checkpoints", False)
        )

        # Learning-rate schedule is defined over the full optimization horizon.
        steps_per_epoch = len(self.train_loader)
        if steps_per_epoch == 0:
            raise ValueError("Training loader is empty")
        if isinstance(self.val_loader, Sized) and len(self.val_loader) == 0:
            raise ValueError("Validation loader is empty")
        self.total_steps = max(1, steps_per_epoch * self.cfg["n_epoch"])
        if self.cfg["lr_scheduler"]["type"] == "cos":
            self.lr_schedule = optax.cosine_decay_schedule(init_value=self.cfg["lr_scheduler"]["lr_init"], decay_steps=self.total_steps, alpha=0.0)
        elif self.cfg["lr_scheduler"]["type"] == "linear":
            self.lr_schedule = optax.linear_schedule(init_value=self.cfg["lr_scheduler"]["lr_init"], end_value=self.cfg["lr_scheduler"].get("lr_final", 0.0), transition_steps=self.total_steps)
        elif self.cfg["lr_scheduler"]["type"] == "const":
            self.lr_schedule = optax.constant_schedule(self.cfg["lr_scheduler"]["lr_init"])
        else:
            raise ValueError(f"Unknown lr_scheduler type: {self.cfg['lr_scheduler']['type']}")

        self.optim = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(learning_rate=self.lr_schedule)
        )
        self.opt_state = self.optim.init(eqx.filter(self.model, eqx.is_inexact_array))

        # Horizon scheduling controls rollout length during training.
        self.T_valid = int(self.cfg["n_rollout_valid"])
        self.T_init = int(self.cfg["horizon_scheduler"]["T_init"])
        self.T_final = int(self.cfg["horizon_scheduler"]["T_final"])
        self.n_epoch = int(self.cfg["n_epoch"])
        pred_mode = self.cfg.get("pred_mode", "state")
        assert pred_mode in ["state", "pose"]
        if self.cfg["horizon_scheduler"]["type"] == "linear":
            self.T_schedule = lambda epoch: self.T_init + round((self.T_final - self.T_init) * epoch / self.n_epoch)
        elif self.cfg["horizon_scheduler"]["type"] == "log":
            log_alpha = self.cfg["horizon_scheduler"].get("log_alpha", 1.0)
            self.T_schedule = lambda epoch: self.T_init + jnp.floor((self.T_final + 1 -1e-5 - self.T_init) * jnp.log1p(log_alpha * epoch / self.n_epoch) / jnp.log1p(log_alpha))
        elif self.cfg["horizon_scheduler"]["type"] == "const":
            self.T_schedule = lambda epoch: self.T_final
        else:
            raise ValueError(f"Unknown horizon_scheduler type: {self.cfg['horizon_scheduler']['type']}")
        self.step_weights = make_linear_step_weights(self.T_final, float(self.cfg["step_weight_ub"]))
        self.step_weights_eval = jnp.ones((self.T_valid,))

        self.batch_size = self.cfg["batch_size"]
        reach_cfg = self.cfg.get("reach", {})
        # Reachability scheduling and settings.
        self.reach_mode = reach_cfg.get("mode", "none")
        assert self.reach_mode in ["none", "mid", "after"]
        self.reach_every = int(reach_cfg.get("every", 1))
        self.reach_after = float(reach_cfg.get("after", 0.5))
        self.reach_eps_init = float(reach_cfg.get("eps_init", 0.0))
        self.reach_eps_final = float(reach_cfg.get("eps_final", 0.01))
        self.reach_eps_schedule = lambda step: self.reach_eps_init + (self.reach_eps_final - self.reach_eps_init) * jnp.minimum(1.0, step / self.total_steps)
        self.reach_weight = float(reach_cfg.get("weight", 0.0))
        self.reach_splits = reach_cfg.get("splits", {})
        self.reach_batch_size = int(reach_cfg.get("batch_size", self.batch_size))

        assert loss_fn is not None, "loss_fn must be provided to Trainer."
        self.loss_fn = loss_fn

        self._build_steps()

        self.best_val = np.inf
        self.global_step = 0

    def _build_steps(self):
        optim = self.optim

        @eqx.filter_jit
        def train_step(model, opt_state, X, U, key, enable_reach, reach_eps):
            def loss_fn(m):
                loss, metrics = self.loss_fn(m, X, U, enable_reach, key, self.step_weights, reach_eps, self.reach_batch_size)
                return loss, metrics

            (loss, metrics), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
            updates, opt_state = optim.update(grads, opt_state, params=eqx.filter(model, eqx.is_inexact_array))
            model = eqx.apply_updates(model, updates)
            return model, opt_state, loss, metrics

        @eqx.filter_jit
        def eval_step(model, X, U, key, enable_reach, reach_eps):
            loss, metrics = self.loss_fn(model, X, U, enable_reach, key, self.step_weights_eval, reach_eps)
            return loss, metrics

        self._train_step = train_step
        self._eval_step = eval_step

    def _current_lr(self) -> float:
        return float(self.lr_schedule(self.global_step))

    # -------------- public loop --------------

    def run(self):
        # Only "mid" mode enables the reachability term from the first step.
        reach_enabled = self.reach_mode == "mid"
        last_T = self.T_init
        for epoch in range(1, self.cfg["n_epoch"] + 1):
            curr_T = int(self.T_schedule(epoch))
            if curr_T != last_T:
                print(f"Epoch {epoch}: updating curr_T from {last_T} to {curr_T}")
                jax.clear_caches()
                last_T = curr_T
            if self.reach_mode == "after" and epoch >= int(self.reach_after * self.cfg["n_epoch"]):
                reach_enabled = True
            # ---- train ----
            train_metrics = _MetricMeans()
            for batch in self.train_loader:
                X = batch["observations"]
                U = batch["actions"]
                if X.shape[0] == 0:
                    continue

                # Training uses a scheduled rollout horizon, while validation stays fixed.
                X = X[:, :curr_T + 1, :]
                U = U[:, :curr_T, :]

                self.key, subk = jax.random.split(self.key)

                run_reach = reach_enabled and self.global_step % self.reach_every == 0

                curr_reach_eps = jnp.array(self.reach_eps_schedule(self.global_step))
                self.model, self.opt_state, loss, metrics = self._train_step(self.model, self.opt_state, X, U, subk, run_reach, curr_reach_eps)

                batch_metrics = jax.device_get({**metrics, "loss": loss})
                train_metrics.add(batch_metrics, X.shape[0])
                if self.logger is not None and self.global_step % self._log_every == 0:
                    iter_fields = _log_fields("train", batch_metrics)
                    iter_fields["train/iter_loss"] = iter_fields.pop("train/loss")
                    self.logger.log(
                        {**iter_fields,
                         "lr": self._current_lr(), "epoch": epoch, "global_step": self.global_step,
                         "reach_eps": float(curr_reach_eps)},
                        step=self.global_step
                    )
                self.global_step += 1

            train_means = train_metrics.mean("Training")

            # ---- validate ----
            val_metrics = _MetricMeans()
            for val_batch in self.val_loader:
                Xv = val_batch["observations"]
                Uv = val_batch["actions"]
                if Xv.shape[0] == 0:
                    continue
                Xv = Xv[:, :self.T_valid + 1, :]
                Uv = Uv[:, :self.T_valid, :]
                self.key, subk = jax.random.split(self.key)
                vloss, vmetrics = self._eval_step(self.model, Xv, Uv, subk, False, curr_reach_eps)
                val_metrics.add(jax.device_get({**vmetrics, "loss": vloss}), Xv.shape[0])
            val_means = val_metrics.mean("Validation")
            va_loss = float(val_means["loss"])

            if self.logger is not None:
                self.logger.log(
                    {**_log_fields("train", train_means), **_log_fields("val", val_means),
                     "lr": self._current_lr(), "epoch": epoch, "T": curr_T,
                     "global_step": self.global_step},
                    step=self.global_step
                )

            # ---- ckpt ----
            if va_loss < self.best_val:
                self.best_val = va_loss
                path_base = f"{self.out_dir}/best_model"
                self.save_fn(path_base, self.model, self.opt_state, self.global_step, self.cfg_full)

                if self._save_ckpts_to_wandb:
                    self.logger.save(path_base + ".eqx")
                    self.logger.save(path_base + ".npz")

            if epoch == self.cfg["n_epoch"]:
                path_base = f"{self.out_dir}/last_model"
                self.save_fn(path_base, self.model, self.opt_state, self.global_step, self.cfg_full)
                if self._save_ckpts_to_wandb:
                    self.logger.save(path_base + ".eqx")
                    self.logger.save(path_base + ".npz")

        if self.logger is not None:
            self.logger.finish()
