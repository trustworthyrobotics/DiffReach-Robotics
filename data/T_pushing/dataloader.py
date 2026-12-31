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
    abs_pose: bool
    obs: jnp.ndarray         # [M, n_sample, 2K]         (relative keypoints)
    act: jnp.ndarray         # [M, n_sample, 2]          (pusher velocity vx, vy)
    pusher_pos: jnp.ndarray  # [M, n_sample, 2]          (xp, yp)
    weights: jnp.ndarray     # [M, n_roll]

    def __len__(self) -> int:
        return int(self.obs.shape[0])

    def get(self, idx: Union[int, jnp.ndarray, np.ndarray]) -> Dict[str, jnp.ndarray]:
        return {
            "observations": self.obs[idx], # [B, n_sample, 2K]
            "actions":      self.act[idx][..., :-1, :], # [B, n_sample-1, 2]
            "weights":      self.weights[idx],
            "pusher_pos":   self.pusher_pos[idx],
        }

    def update_weights(self,
                       indices: Union[np.ndarray, jnp.ndarray],
                       new_weight: Union[np.ndarray, jnp.ndarray],
                       weight_ub: float) -> "DynamicsDataset":
        W = np.array(self.weights)
        if indices.ndim == 1:
            W[indices] *= np.reshape(np.array(new_weight), (-1, 1))
            W[indices] = np.clip(W[indices], 1.0, weight_ub)
        elif indices.ndim == 2:
            i = indices[:, 0]; j = indices[:, 1]
            W[i, j] *= np.array(new_weight)
            W[i, j] = np.clip(W[i, j], 1.0, weight_ub)
        else:
            raise AssertionError("Unknown indices shape")
        return DynamicsDataset(
            abs_pose=self.abs_pose, obs=self.obs, act=self.act, pusher_pos=self.pusher_pos,
            weights=jnp.asarray(W, dtype=self.weights.dtype),
        )

def _rotate_xy_pairs(arr: np.ndarray, theta: np.ndarray) -> None:
    """Rotate stacked xy pairs in place, with one angle per window."""
    c = np.cos(theta)[:, None, None]
    s = np.sin(theta)[:, None, None]
    x, y = arr[..., 0::2], arr[..., 1::2]
    xr = c * x - s * y
    yr = s * x + c * y
    arr[..., 0::2] = xr
    arr[..., 1::2] = yr


def normalize_angles(episodes):
    # episodes shape: [Batch, Time, State]
    angles = episodes[:, :, -1]
    
    # 1. Map the starting angle of each batch to [0, 2*pi)
    start_angles = angles[:, 0]
    normalized_starts = start_angles % (2 * np.pi)
    
    # Calculate the shift needed for the start
    shift = normalized_starts - start_angles
    
    # Apply initial shift to the entire trajectory to preserve relative motion
    # We use [:, None] to broadcast the shift across the Time dimension
    angles_shifted = angles + shift[:, None]
    
    # 2. Unwrap along the Time dimension (axis=1) to remove 2*pi jumps
    # This ensures that if the object spins multiple times, 
    # the angle becomes 3*pi, 4*pi etc. rather than jumping back to 0.
    continuous_angles = np.unwrap(angles_shifted, axis=1)
    
    # Update the original array
    episodes[:, :, -1] = continuous_angles
    
    return episodes

def load_dynamics_dataset(
    data_cfg: dict, train_cfg: dict, phase: str, seed: int = 0,
) -> DynamicsDataset:
    """Load windows of relative keypoints or pose, pusher position, and actions."""
    n_his = int(train_cfg["n_history"])
    n_roll = int(train_cfg["horizon_scheduler"]["T_final"] if phase == "train" else train_cfg["n_rollout_valid"])
    train_ratio = float(train_cfg["train_valid_ratio"])
    noise_std = float(train_cfg["noise"]) if phase == "train" else 0.0
    augment_en = bool(train_cfg["data_augment"])
    pred_mode = str(train_cfg["pred_mode"])
    assert pred_mode in ("state", "pose"), f"Unknown pred_mode {pred_mode}"

    data_file_name = os.path.join(train_cfg["data_dir"], "data.p")
    with open(data_file_name, "rb") as fp:
        episodes = split_episodes(pickle.load(fp), phase, train_ratio)

    n_sample = window_size(episodes.shape[1], n_his, n_roll)
    scale = float(data_cfg["scale"])
    episodes /= scale
    state_dim = int(data_cfg["state_dim"])
    pose_dim = int(data_cfg["pose_dim"])
    action_dim = int(data_cfg["action_dim"])
    pose_end = state_dim + pose_dim
    if pred_mode == "pose":
        # Restore the original angle units before adding observation noise.
        episodes[..., pose_end - 1] *= scale

    windows = episode_windows(episodes, n_sample)
    n_episodes, n_starts = windows.shape[:2]
    n_windows = n_episodes * n_starts
    perm = np.random.default_rng(seed).permutation(n_windows)
    indices = np.divmod(perm, n_starts)

    obs_slice = slice(0, state_dim) if pred_mode == "state" else slice(state_dim, pose_end)
    obs = shuffled_observations(windows[..., obs_slice], indices, noise_std, seed)
    pusher_pos = windows[..., pose_end:-action_dim][indices]
    act = windows[..., -action_dim:][indices]

    if phase == "train" and augment_en:
        if pred_mode != "pose":
            raise NotImplementedError("Data augmentation only implemented for 'pose' pred_mode")
        seed_aug = seed * 1664525 + 1013904223
        theta = np.random.default_rng(seed_aug).uniform(0.0, 2.0 * np.pi, size=n_windows)[perm]
        _rotate_xy_pairs(obs[..., :2], theta)
        obs[..., -1] = obs[..., -1] + theta[:, None]
        _rotate_xy_pairs(pusher_pos, theta)
        _rotate_xy_pairs(act, theta)

    if pred_mode == "pose":
        obs = normalize_angles(obs)
    abs_pose = data_cfg.get("abs_pose", False)
    if abs_pose:
        obs = np.concatenate([obs, pusher_pos], axis=-1)

    return DynamicsDataset(
        abs_pose=abs_pose,
        obs=jnp.asarray(obs),
        act=jnp.asarray(act),
        pusher_pos=jnp.asarray(pusher_pos),
        weights=jnp.ones((n_windows, n_roll), dtype=jnp.float32),
    )


class Dataloader:
    """
    Minimal JAX-friendly dataloader for single-device training.

    - Iterating over the dataloader yields exactly ONE epoch.
    - Shuffles indices each epoch with an internal PRNGKey (unless shuffle=False).
    - Returns batches as dicts with keys:
        {"observations", "actions", "weights", "pusher_pos", "indices"}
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

    config_path = "configs/T_pushing.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    config = OmegaConf.create(config)
    data_cfg = config["data"]
    train_mode = config["settings"]["train_mode"]
    tr_cfg = config[f"train_{train_mode}"]
    dl_train, dl_valid = build_loaders(data_cfg, tr_cfg, train_mode, seed=0)