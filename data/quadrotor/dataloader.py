from __future__ import annotations
from dataclasses import dataclass
import os
from typing import Dict, Iterator, Union
import pickle

import numpy as np
import jax
import jax.numpy as jnp

from data._windowing import (
    episode_windows,
    positive_batch_size,
    shuffled_observations,
    split_episodes,
    window_size,
)


@dataclass
class DynamicsDataset:
    obs: jnp.ndarray         # [M, n_sample, 15/6]
    act: jnp.ndarray         # [M, n_sample, 3/4]
    weights: jnp.ndarray     # [M, n_roll]

    def __len__(self) -> int:
        return int(self.obs.shape[0])

    def get(self, idx: Union[int, jnp.ndarray, np.ndarray]) -> Dict[str, jnp.ndarray]:
        return {
            "observations": self.obs[idx],
            "actions":      self.act[idx][..., :-1, :],
            "weights":      self.weights[idx],
        }

def load_dynamics_dataset(
    data_cfg: dict, train_cfg: dict, phase: str, seed: int = 0,
) -> DynamicsDataset:
    n_his = int(train_cfg["n_history"])
    n_roll = int(train_cfg["horizon_scheduler"]["T_final"] if phase == "train" else train_cfg["n_rollout_valid"])
    train_ratio = float(train_cfg["train_valid_ratio"])
    noise_std = float(train_cfg["noise"]) if phase == "train" else 0.0

    data_file_name = os.path.join(train_cfg["data_dir"], "data.p")
    with open(data_file_name, "rb") as fp:
        episodes = split_episodes(pickle.load(fp), phase, train_ratio)

    n_sample = window_size(episodes.shape[1], n_his, n_roll)
    episodes /= float(data_cfg["scale"])
    feature_dim = episodes.shape[2]
    if feature_dim == 18:
        state_dim, action_dim = 15, 3  # pos, vel, rpy, rates, vel_cmd
    elif feature_dim == 19:
        state_dim, action_dim = 15, 4
    elif feature_dim == 9:
        state_dim, action_dim = 6, 3  # pos, vel
    else:
        raise ValueError(f"Unknown data dimension: {feature_dim}")

    # Both quadrotor models standardize their inputs internally. Keep the
    # rollout states, commands and targets in the same units as at inference.
    if phase == "train" and train_cfg.get("standardize", False):
        stats_path = os.path.join(train_cfg["data_dir"], "norm_stats.npz")
        if not os.path.exists(stats_path):
            mean = np.mean(episodes, axis=(0, 1))
            std = np.std(episodes, axis=(0, 1)) + 1e-6
            np.savez(stats_path, mean=mean, std=std)

    windows = episode_windows(episodes, n_sample)
    n_episodes, n_starts = windows.shape[:2]
    n_windows = n_episodes * n_starts
    perm = np.random.default_rng(seed).permutation(n_windows)
    indices = np.divmod(perm, n_starts)
    obs = shuffled_observations(windows[..., :state_dim], indices, noise_std, seed)
    act = windows[..., -action_dim:][indices]

    return DynamicsDataset(
        obs=jnp.asarray(obs),
        act=jnp.asarray(act),
        weights=jnp.ones((n_windows, n_roll), dtype=jnp.float32),
    )


class Dataloader:
    """
    Minimal JAX-friendly dataloader for single-device training.

    - Iterating over the dataloader yields exactly ONE epoch.
    - Shuffles indices each epoch with an internal PRNGKey (unless shuffle=False).
    - Returns batches as dicts with keys:
        {"observations", "actions", "weights", "indices"}
    - Works with the provided DynamicsDataset (dataset.get(...) slices JAX arrays).

    Example:
        ds = load_dynamics_dataset(config, phase="train")
        dl = Dataloader(ds, batch_size=128, seed=0, shuffle=True, drop_last=True)
        for batch in dl:  # one epoch
            train_step(batch)
        # next epoch:
        for batch in dl:
            train_step(batch)
    """

    def __init__(self,
                 dataset,
                 batch_size: int,
                 *,
                 seed: int = 0,
                 shuffle: bool = True,
                 drop_last: bool = True):
        self.dataset = dataset
        self.batch_size = positive_batch_size(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self._key = jax.random.PRNGKey(int(seed))

    def __len__(self) -> int:
        n = len(self.dataset)
        return (n // self.batch_size) if self.drop_last else ( (n + self.batch_size - 1) // self.batch_size )

    def __iter__(self) -> Iterator[Dict[str, jnp.ndarray]]:
        # advance RNG for this epoch
        self._key, sub = jax.random.split(self._key)
        N = len(self.dataset)

        if self.shuffle:
            perm = jax.random.permutation(sub, N)
        else:
            perm = jnp.arange(N)

        if self.drop_last:
            limit = (N // self.batch_size) * self.batch_size
            perm = perm[:limit]

        # yield contiguous slices of the permutation
        for start in range(0, perm.shape[0], self.batch_size):
            idx = perm[start:start + self.batch_size]  # [B]
            batch = self.dataset.get(idx)              # dict of jnp arrays
            batch["indices"] = idx
            yield batch

def build_loaders(
    data_cfg: dict, train_cfg: dict, train_mode: str, seed: int = 0
) -> tuple[ Dataloader, Dataloader]:
    """
    Builds train and valid dataloaders from config.
    Also returns the full dataset stats (DynamicsDataset) for reference.
    """
    batch_size = positive_batch_size(train_cfg["batch_size"])
    ds_train = load_dynamics_dataset(data_cfg, train_cfg, seed=seed, phase="train")
    ds_valid = load_dynamics_dataset(data_cfg, train_cfg, seed=seed, phase="valid")

    dl_train = Dataloader(
        dataset=ds_train,
        batch_size=batch_size,
        seed=seed,
        shuffle=True,
        drop_last=True,
    )

    dl_valid = Dataloader(
        dataset=ds_valid,
        batch_size=batch_size,
        seed=seed + 1,
        shuffle=False,
        drop_last=False,
    )

    return dl_train, dl_valid

if __name__ == "__main__":
    # simple test
    import yaml
    from omegaconf import DictConfig, OmegaConf

    config_path = "configs/quadrotor.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    config = OmegaConf.create(config)
    data_cfg = config["data"]
    train_mode = config["settings"]["train_mode"]
    tr_cfg = config[f"train_{train_mode}"]
    dl_train, dl_valid = build_loaders(data_cfg, tr_cfg, train_mode, seed=0)