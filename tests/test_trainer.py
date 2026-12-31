import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

import train as train_cli
from training.trainer import Trainer


def batch(size, value):
    return {
        "observations": jnp.full((size, 2, 1), float(value)),
        "actions": jnp.zeros((size, 1, 1)),
    }


def loss_fn(model, X, U, enable_reach, key, step_weights, reach_eps, reach_bs=32):
    loss = X.mean() + 0 * model
    metrics = {"mse": 2 * loss, "mse_per_step": jnp.stack([loss])}
    if enable_reach:
        metrics.update(reach_volume=10 * loss, reach_penalty=loss)
        if X.shape[0] == 3:
            metrics["picard_inclusion_rate"] = jnp.array(0.75)
    return loss, metrics


def config(tmp_path, epochs=1):
    return {
        "settings": {"train_mode": "dt_dyn"},
        "train_dt_dyn": {
            "out_dir": str(tmp_path),
            "lr_scheduler": {"type": "const", "lr_init": 0.001},
            "n_epoch": epochs,
            "n_rollout_valid": 1,
            "horizon_scheduler": {"type": "const", "T_init": 1, "T_final": 1},
            "step_weight_ub": 1,
            "batch_size": 3,
        },
    }


class RecordingLogger:
    def __init__(self):
        self.records = []
        self.finished = False

    def log(self, fields, step):
        assert fields["global_step"] == step
        self.records.append(fields)

    def save(self, path):
        pytest.fail(f"Unexpected logger checkpoint save for {path}")

    def finish(self):
        self.finished = True


class ValidationLoader:
    def __init__(self, epochs):
        self.epochs = iter(epochs)

    def __iter__(self):
        return iter(next(self.epochs))


def make_trainer(cfg, train, val, checkpoints, logger=None):
    def record_checkpoint(path, model, opt_state, step, cfg):
        checkpoints.append((Path(path).name, step))

    return Trainer(
        model=jnp.array(0.0),
        train_loader=train,
        val_loader=val,
        save_fn=record_checkpoint,
        cfg_full=cfg,
        logger=logger,
        loss_fn=loss_fn,
    )


def test_epoch_metrics_and_best_checkpoint_use_example_weights(tmp_path):
    cfg = config(tmp_path, epochs=2)
    cfg["train_dt_dyn"]["reach"] = {"mode": "mid", "every": 2}
    train = [batch(3, 1), batch(1, 9), batch(2, 4)]
    # Epoch 1 wins by example mean (3 vs. 4). A batch mean would choose epoch 2.
    val = ValidationLoader([[batch(3, 1), batch(1, 9)], [batch(3, 4), batch(1, 4)]])
    logger = RecordingLogger()
    checkpoints = []
    trainer = make_trainer(cfg, train, val, checkpoints, logger)
    trainer.run()

    first, second = [fields for fields in logger.records if "val/loss" in fields]
    assert first["train/loss"] == pytest.approx(20 / 6)
    assert first["train/mse"] == pytest.approx(40 / 6)
    assert first["train/mse_per_step"] == pytest.approx([20 / 6])
    assert first["val/loss"] == pytest.approx(3)
    assert first["val/mse"] == pytest.approx(6)
    assert second["val/loss"] == pytest.approx(4)
    assert trainer.best_val == pytest.approx(3)
    assert checkpoints == [("best_model", 3), ("last_model", 6)]
    assert logger.finished

    assert first["train/reach_volume"] == pytest.approx(22)
    assert first["train/reach_penalty"] == pytest.approx(2.2)
    assert first["train/picard_inclusion_rate"] == pytest.approx(0.75)
    assert "val/reach_volume" not in first
    assert "val/picard_inclusion_rate" not in first
    assert second["train/reach_volume"] == pytest.approx(90)
    assert "train/picard_inclusion_rate" not in second
    iterations = [fields for fields in logger.records if "train/iter_loss" in fields]
    assert iterations[0]["train/picard_inclusion_rate"] == pytest.approx(0.75)
    assert "train/reach_volume" not in iterations[1]
    assert "train/reach_penalty" not in iterations[1]
    assert "train/picard_inclusion_rate" not in iterations[1]
    assert "train/picard_inclusion_rate" not in iterations[2]


def test_training_without_logger_or_wandb_config(tmp_path):
    checkpoints = []
    trainer = make_trainer(config(tmp_path), [batch(1, 1)], [batch(1, 2)], checkpoints)
    trainer.run()

    assert trainer.best_val == pytest.approx(2)
    assert checkpoints == [("best_model", 1), ("last_model", 1)]


@pytest.mark.parametrize("empty", ["Training", "Validation"])
def test_empty_loader_fails_clearly(tmp_path, empty):
    train = [] if empty == "Training" else [batch(1, 1)]
    val = ValidationLoader([[]]) if empty == "Validation" else [batch(1, 2)]
    checkpoints = []
    with pytest.raises(ValueError, match=f"{empty} loader is empty"):
        make_trainer(config(tmp_path), train, val, checkpoints).run()
    assert checkpoints == []


def test_training_entrypoint_passes_seed_and_saves_resolved_config(tmp_path, monkeypatch):
    with (tmp_path / "data.p").open("wb") as dataset:
        pickle.dump(np.random.default_rng(0).normal(size=(4, 3, 9)), dataset)
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/quadrotor.yaml")
    cfg.settings.train_mode = "dt_dyn"
    cfg.settings.seed = 17
    tr_cfg = cfg.train_dt_dyn
    tr_cfg.merge_with({
        "out_dir": str(tmp_path / "run"),
        "data_dir": str(tmp_path),
        "train_valid_ratio": 0.5,
        "architecture": [4],
        "batch_size": 3,
        "n_epoch": 1,
        "n_rollout_valid": 1,
        "horizon_scheduler": {"type": "const", "T_final": 1},
        "reach": {"mode": "none"},
        "wandb": {"enabled": False},
    })

    original_run = Trainer.run

    def check_seed_then_run(self):
        np.testing.assert_array_equal(self.key, jax.random.PRNGKey(17))
        original_run(self)

    monkeypatch.setattr(Trainer, "run", check_seed_then_run)
    train_cli.main.__wrapped__(cfg)

    out_dir = Path(tr_cfg.out_dir)
    resolved = yaml.safe_load((out_dir / "config.yaml").read_text())
    for name in ("best_model", "last_model"):
        assert (out_dir / f"{name}.eqx").is_file()
        with np.load(out_dir / f"{name}.npz", allow_pickle=False) as metadata:
            assert metadata["step"].item() == 1
            assert yaml.safe_load(metadata["config"].item()) == resolved
