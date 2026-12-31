# DiffReach-Robotics

Robotics experiments for **Parallel Differentiable Reachability for Learning and Planning with Certified Neural Dynamics and Controllers** (RSS 2026). The T-pushing and quadrotor tasks use the DiffReach engine for certified training and reachability-aware model predictive control (MPC).

[Project page](https://trustworthyrobotics.github.io/diffreach_site/) · [arXiv](https://arxiv.org/abs/2605.25346) · [Video](https://www.youtube.com/watch?v=E6zeKt26TcM)

## Setup

Install [uv](https://docs.astral.sh/uv/) and use Python 3.12. Run the commands from the repository root so Hydra and the application can find `configs/`, `DiffReach/`, and the relative data and checkpoint paths.

```bash
git clone --recurse-submodules https://github.com/trustworthyrobotics/DiffReach-Robotics.git
cd DiffReach-Robotics
uv venv --python 3.12
source .venv/bin/activate
```

For an existing clone, run `git submodule update --init --recursive` to materialize the pinned engine. The pinned engine installs CPU JAX by default. The Git settings below fetch a nested dependency over HTTPS for this command only.

```bash
CC=cc GIT_CONFIG_COUNT=1 \
  GIT_CONFIG_KEY_0=url.https://github.com/.insteadOf \
  GIT_CONFIG_VALUE_0=git@github.com: \
  uv pip install -r DiffReach/pyproject.toml -r pyproject.toml
uv pip check
```

For CUDA 12, add `--extra cuda12` to the install command. The root `uv.lock` covers the robotics dependencies and the optional test group. Use the command above for the combined environment.

On Linux, a source build of the engine's `pycddlib` dependency needs a C compiler and GMP development headers (for example, `build-essential` and `libgmp-dev` on Debian/Ubuntu). Set `CC` to an available compiler if your Python build refers to one that is missing. OpenCV may require the system `libGL.so.1` library (`libgl1` on Debian/Ubuntu).

## Data and training

Download the [T-pushing and quadrotor datasets](https://drive.google.com/file/d/1Meqxaz1XJUiVPDz7kKwizS_mYJ4n4Qtb/view?usp=sharing) and extract `datasets/` beside `configs/`. Each task/mode expects `datasets/<task>_<mode>/data.p`. With quadrotor standardization enabled, the training loader creates `norm_stats.npz` from the training split if absent. Keep it with the dataset for checkpoint loading. The model normalizes its inputs once and returns physical units. Older checkpoints trained with standardization should be re-evaluated because earlier versions also normalized the data in the loader.

| Task (`--config-name`) | Training modes (`settings.train_mode`) |
| --- | --- |
| `T_pushing` | `dt_dyn`, `ct_dyn`, `ct_ctl`. Train `ct_dyn` before `ct_ctl`. |
| `quadrotor` | `dt_dyn`, `ct_ctl`. The controller uses analytical continuous-time dynamics. |

Choose a task and mode from the table, then run the certified or regular command. Training logs to the console and saves checkpoints locally by default. To enable W&B, pass `"$train_section.wandb.enabled=true"` after configuring your account.

```bash
task=T_pushing
mode=dt_dyn
train_section=train_$mode

# Certified training
python train.py --config-name "$task" "settings.train_mode=$mode"

# Regular training
python train.py --config-name "$task" "settings.train_mode=$mode" \
    "$train_section.reach.mode=none" "$train_section.wandb.run_name=regular"
```

Each episode needs at least `n_history` plus the requested rollout length in time samples. Leave enough training windows for at least one full batch. Validation includes the final partial batch and weights metrics by example count.

For continuous-time reachability losses, `train/picard_inclusion_rate` reports the fraction of component checks that passed on batches where the penalty ran. A value below one signals inconclusive enclosures. The penalty still contributes to the objective. The MPC collision costs use sampled box corners and do not certify collision avoidance.

Default checkpoints are under `output/runs/<task>_<mode>/{certified,regular}/`. Loaders expect `config.yaml` and `best_model.eqx` together. T-pushing controller training uses `testing.certified.ct_dyn_dir` by default for both commands. To train against a different continuous-time dynamics checkpoint, pass `train_ct_ctl.ct_dyn_dir=path/to/run`.

## Planning

After training, run `python -m planning.T_pushing.plan` or `python -m planning.quadrotor.plan` from the root. Both planners load the discrete-time dynamics and continuous-time controller from the selected `testing.mode` preset. If you renamed or timestamped the runs, override `testing.<mode>.dt_dyn_dir` and `testing.<mode>.ct_ctl_dir` with the actual checkpoint directories. Quadrotor can use the built-in PID controller with `planning.use_pid=True`. T-pushing requires absolute pose prediction with control enabled and pose prediction when using disturbances. Planning outputs are written under the task's `planning.out_path` in `output/`.

The configurations default to uniform disturbances. Set `planning.disturbance.init` and `planning.disturbance.inter` using these values, or pass `planning.disturbance.type=none`.

| Task | Large (`init`, `inter`) | Small (`init`, `inter`) |
| --- | --- | --- |
| T-pushing | `0.05`, `0.015` | `0.02`, `0.005` |
| Quadrotor | `0.3`, `0.02` | `0.1`, `0.005` |

| Experiment | `testing.mode` | `planning.reach_in_obj.enable` | `planning.refinement.enable` | `planning.refinement.reach_in_obj.enable` |
| --- | --- | --- | --- | --- |
| Reachability-aware MPC with gradient refinement | `certified` | `True` | `True` | `True` |
| Reachability-aware MPC without gradient refinement | `certified` | `True` | `False` | `False` |
| Regular MPC with certified models | `certified` | `False` | `False` | `False` |
| Regular MPC with regular models | `regular` | `False` | `False` | `False` |

For example, run T-pushing with reachability-aware MPC, gradient refinement, and large disturbances.

```bash
python -m planning.T_pushing.plan testing.mode=certified \
    planning.disturbance.init=0.05 planning.disturbance.inter=0.015 \
    planning.reach_in_obj.enable=True planning.refinement.enable=True \
    planning.refinement.reach_in_obj.enable=True
```

## Checks

The configuration checks need no datasets, checkpoints, or W&B login.

```bash
python train.py --config-name T_pushing --cfg job
python train.py --config-name quadrotor --cfg job
python -m planning.T_pushing.plan --cfg job
python -m planning.quadrotor.plan --cfg job
uv lock --check
```

To run the test suite in the same environment, install the optional test group.

```bash
uv pip install --group test
python -m pytest -q
```

## License

The original DiffReach-Robotics code and documentation are available under the [MIT License](LICENSE).

The [DiffReach submodule](DiffReach) has its own license and third-party notices. External datasets and dependencies are outside this MIT grant.

## Citation

```bibtex
@inproceedings{shen2026diffreach,
  title={Parallel Differentiable Reachability for Learning and Planning with Certified Neural Dynamics and Controllers},
  author={Keyi Shen and Glen Chou},
  booktitle={Proceedings of Robotics: Science and Systems (RSS)},
  year={2026}
}
```
