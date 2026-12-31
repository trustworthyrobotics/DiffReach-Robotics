import pickle

import numpy as np
import pytest

from data.T_pushing import dataloader as pushing
from data.quadrotor import dataloader as quadrotor


SEED = 23
SCALE = 3.5
PUSHING_DIMS = {"state_dim": 4, "pose_dim": 3, "action_dim": 2}


def write_episodes(tmp_path, episodes):
    with (tmp_path / "data.p").open("wb") as fp:
        pickle.dump(episodes, fp)


def config(tmp_path):
    return {
        "data_dir": str(tmp_path), "batch_size": 5, "train_valid_ratio": 0.6,
        "n_history": 2, "horizon_scheduler": {"T_final": 2}, "n_rollout_valid": 1,
        "noise": 0.03, "pred_mode": "state", "data_augment": False,
    }


def loop_windows(episodes, size):
    return np.stack([
        episode[start:start + size]
        for episode in episodes
        for start in range(len(episode) - size + 1)
    ])


def check_batches(loader, obs, actions, rollout):
    batches = list(loader)
    assert len(batches) == len(loader)
    sizes = [len(batch["indices"]) for batch in batches]
    expected_sizes = [5] * (len(obs) // 5)
    if not loader.drop_last and len(obs) % 5:
        expected_sizes.append(len(obs) % 5)
    assert sizes == expected_sizes
    indices = np.concatenate([batch["indices"] for batch in batches])
    assert len(np.unique(indices)) == len(indices)
    if not loader.shuffle:
        np.testing.assert_array_equal(indices, np.arange(len(obs)))
    for batch in batches:
        idx = np.asarray(batch["indices"])
        np.testing.assert_allclose(batch["observations"], obs[idx], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(batch["actions"], actions[idx, :-1], rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(batch["weights"], np.ones((len(idx), rollout)))


@pytest.mark.parametrize("pred_mode", ["state", "pose"])
def test_pushing_windows(tmp_path, pred_mode):
    episodes = np.arange(5 * 6 * 11, dtype=np.float32).reshape(5, 6, 11)
    episodes[..., 6] = [-0.4, 0.1, 0.4, 6.1, 0.15, 0.5]
    write_episodes(tmp_path, list(episodes))
    pose = pred_mode == "pose"
    data_cfg = {"scale": SCALE, **PUSHING_DIMS, "abs_pose": pose}
    train_cfg = dict(config(tmp_path), pred_mode=pred_mode, data_augment=pose)
    rng_state = np.random.get_state()
    train, valid = pushing.build_loaders(data_cfg, train_cfg, "dt_dyn", seed=SEED)
    np.testing.assert_equal(np.random.get_state(), rng_state)

    for loader, split, rollout in [(train, episodes[:3], 2), (valid, episodes[3:], 1)]:
        windows = loop_windows(split / SCALE, 2 + rollout)
        obs = windows[..., 4:7].copy() if pose else windows[..., :4].copy()
        pos = windows[..., 7:9].copy()
        act = windows[..., 9:].copy()
        if pose:
            obs[..., 2] *= SCALE
        if loader is train:
            noise = np.random.RandomState(SEED).normal(0, train_cfg["noise"], obs.shape)
            obs += noise.astype(np.float32)
        if pose and loader is train:
            rotation = np.random.default_rng(SEED * 1664525 + 1013904223)
            for i in range(len(windows)):
                theta = rotation.uniform(0, 2 * np.pi)
                c, s = np.cos(theta), np.sin(theta)
                matrix = np.array([[c, -s], [s, c]])
                obs[i, :, :2] = obs[i, :, :2] @ matrix.T
                pos[i] = pos[i] @ matrix.T
                act[i] = act[i] @ matrix.T
                obs[i, :, 2] = obs[i, :, 2] + np.full(obs.shape[1], theta)
        if pose:
            for angles in obs[..., 2]:
                angles[:] = np.unwrap(angles + (angles[0] % (2 * np.pi) - angles[0]))
            obs = np.concatenate([obs, pos], axis=-1)

        perm = np.random.default_rng(SEED).permutation(len(windows))
        np.testing.assert_allclose(loader.dataset.pusher_pos, pos[perm], rtol=1e-6, atol=1e-6)
        for actual, expected in [(loader.dataset.obs, obs), (loader.dataset.act, act)]:
            np.testing.assert_allclose(actual, expected[perm], rtol=1e-6, atol=1e-6)
        check_batches(loader, obs[perm], act[perm], rollout)

    repeat = pushing.load_dynamics_dataset(data_cfg, train_cfg, "train", seed=SEED)
    np.testing.assert_array_equal(repeat.obs, train.dataset.obs)
    np.testing.assert_array_equal(repeat.get(0)["actions"], repeat.act[0, :-1])
    updated = repeat.update_weights(np.array([0]), np.array([3.0]), 2.0)
    assert updated.abs_pose == pose
    np.testing.assert_array_equal(updated.weights[0], [2.0, 2.0])
    np.testing.assert_array_equal(repeat.weights[0], [1.0, 1.0])


@pytest.mark.parametrize("width, state_dim, standardize", [(9, 6, False), (18, 15, True), (19, 15, False)])
def test_quadrotor_windows(tmp_path, width, state_dim, standardize):
    episodes = np.arange(5 * 6 * width, dtype=np.float32).reshape(5, 6, width)
    write_episodes(tmp_path, episodes)
    data_cfg = {"scale": SCALE}
    train_cfg = dict(config(tmp_path), standardize=standardize)
    rng_state = np.random.get_state()
    train, valid = quadrotor.build_loaders(data_cfg, train_cfg, "dt_dyn", seed=SEED)
    np.testing.assert_equal(np.random.get_state(), rng_state)

    scaled = episodes / SCALE
    if standardize:
        mean = scaled[:3].mean(axis=(0, 1))
        std = scaled[:3].std(axis=(0, 1)) + 1e-6
        with np.load(tmp_path / "norm_stats.npz") as stats:
            np.testing.assert_array_equal(stats["mean"], mean)
            np.testing.assert_array_equal(stats["std"], std)
        # Only the model standardizes inputs. Targets retain physical units.

    for loader, split, rollout in [(train, scaled[:3], 2), (valid, scaled[3:], 1)]:
        windows = loop_windows(split, 2 + rollout)
        obs, act = windows[..., :state_dim].copy(), windows[..., state_dim:]
        if loader is train:
            noise = np.random.RandomState(SEED).normal(0, train_cfg["noise"], obs.shape)
            obs += noise.astype(np.float32)

        perm = np.random.default_rng(SEED).permutation(len(windows))
        np.testing.assert_array_equal(loader.dataset.obs, obs[perm])
        np.testing.assert_array_equal(loader.dataset.act, act[perm])
        check_batches(loader, obs[perm], act[perm], rollout)

    repeat = quadrotor.load_dynamics_dataset(data_cfg, train_cfg, "train", seed=SEED)
    np.testing.assert_array_equal(repeat.obs, train.dataset.obs)
    np.testing.assert_array_equal(repeat.get(0)["actions"], repeat.act[0, :-1])


@pytest.mark.parametrize("module,width", [(pushing, 11), (quadrotor, 9)])
def test_degenerate_inputs(tmp_path, module, width):
    data_cfg = {"scale": SCALE, **PUSHING_DIMS}
    train_cfg = config(tmp_path)
    for count in (0, 1):
        write_episodes(tmp_path, np.zeros((count, 4, width), dtype=np.float32))
        with pytest.raises(ValueError, match="nonempty"):
            module.load_dynamics_dataset(data_cfg, train_cfg, "train")

    write_episodes(tmp_path, np.zeros((2, 4, width), dtype=np.float32))
    for ratio in (-0.1, 0, 1, 1.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="train_valid_ratio"):
            module.load_dynamics_dataset(data_cfg, dict(train_cfg, train_valid_ratio=ratio), "valid")

    assert len(module.load_dynamics_dataset(data_cfg, train_cfg, "train")) == 1
    with pytest.raises(ValueError, match="too short"):
        module.load_dynamics_dataset(data_cfg, dict(train_cfg, n_rollout_valid=3), "valid")
    with pytest.raises(ValueError, match="too short"):
        module.load_dynamics_dataset(data_cfg, dict(train_cfg, horizon_scheduler={"T_final": 3}), "train")
    with pytest.raises(ValueError, match="positive"):
        module.load_dynamics_dataset(data_cfg, dict(train_cfg, n_history=0), "train")

    for size in (0, -1, 1.5, True, np.inf, "bad"):
        with pytest.raises(ValueError, match="batch_size"):
            module.Dataloader(None, batch_size=size)
        with pytest.raises(ValueError, match="batch_size"):
            module.build_loaders(data_cfg, dict(train_cfg, batch_size=size), "dt_dyn")
