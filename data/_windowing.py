"""Shared NumPy helpers for episode-based dynamics datasets."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def split_episodes(episodes, phase: str, train_ratio: float) -> np.ndarray:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_valid_ratio must be strictly between 0 and 1")
    n_train = int(len(episodes) * train_ratio)
    if not 0 < n_train < len(episodes):
        raise ValueError("train_valid_ratio must leave nonempty train and valid splits")

    if phase == "train":
        selected = episodes[:n_train]
    elif phase == "valid":
        selected = episodes[n_train:]
    else:
        raise AssertionError(f"Unknown phase {phase}")

    selected = np.array(selected, dtype=np.float32)
    if selected.ndim != 3:
        raise ValueError("Expected episodes with shape (episode, time, feature)")
    return selected


def window_size(n_steps: int, n_history: int, n_rollout: int) -> int:
    if n_history <= 0 or n_rollout <= 0:
        raise ValueError("History and rollout lengths must be positive")
    size = n_history + n_rollout
    if n_steps < size:
        raise ValueError(f"Episodes are too short: need {size} time steps, got {n_steps}")
    return size


def episode_windows(episodes: np.ndarray, size: int) -> np.ndarray:
    """View with axes (episode, window start, time within window, feature)."""
    return np.moveaxis(sliding_window_view(episodes, size, axis=1), -1, -2)


def shuffled_observations(windows, indices, noise_std: float, seed: int) -> np.ndarray:
    if noise_std > 0.0:
        # Overlapping windows need distinct noise in the original episode/start order.
        obs = windows.copy(order="C")
        rng = np.random.RandomState(seed)
        obs += rng.normal(0.0, noise_std, size=obs.shape).astype(obs.dtype)
        return obs[indices]
    return windows[indices]


def positive_batch_size(batch_size: int) -> int:
    try:
        size = int(batch_size)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("batch_size must be a positive integer") from exc
    if (size <= 0 or isinstance(batch_size, (bool, np.bool_))
            or (not isinstance(batch_size, str) and size != batch_size)):
        raise ValueError("batch_size must be a positive integer")
    return size
