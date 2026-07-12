# DiffReach-Robotics

Robotics applications and experiments for:

**Parallel Differentiable Reachability for Learning and Planning with Certified Neural Dynamics and Controllers**  

RSS 2026

#### [[Project Page]](https://trustworthyrobotics.github.io/diffreach_site/) [[arXiv]](https://arxiv.org/abs/2605.25346) [[Video]](https://www.youtube.com/watch?v=E6zeKt26TcM)


---

## Overview

This repository contains robotics applications on certified training of neural dynamics and controllers and reachability-aware model predictive control (MPC) built on top of the [DiffReach](https://github.com/trustworthyrobotics/DiffReach) reachability engine.

---

## Installation
- Install [DiffReach](https://github.com/trustworthyrobotics/DiffReach) as a submodule of this repository.
```bash
git submodule update --init --recursive
```

- We use [uv](https://docs.astral.sh/uv/), a fast Python package and project manager to manage dependencies and virtual environments.
A detailed uv tutorial is available [here](https://docs.astral.sh/uv/guides/install-python/#getting-started).

- You may run following commands to set up the environment and install dependencies. It will install JAX 0.8.1 with CUDA 12.
```bash
uv venv --python=3.12
source .venv/bin/activate
uv pip install -r DiffReach/pyproject.toml
uv pip install --no-deps linrax
uv pip install -r pyproject.toml
```

---

## Usage

### Dataset preparation
You can download the pre-generated datasets for the Tpushing and quadrotor tasks from Google Drive: [link](https://drive.google.com/file/d/1Meqxaz1XJUiVPDz7kKwizS_mYJ4n4Qtb/view?usp=sharing).

Then, unzip the downloaded file and place the dataset folder `datasets/` in the root directory of the repository. The folder structure should look like this:

```
DiffReach-Robotics/
├── configs/
├── datasets/
├── DiffReach/
├── scripts/
├── README.md
└── ...
```

### Model Training

#### Certified Training (with reachability loss)

- Discrete-time dynamics (dt_dyn) for T pushing task:
```bash
python train.py --config-name T_pushing settings.train_mode='dt_dyn'
```
- Continuous-time dynamics (ct_dyn) for T pushing task:
```bash
python train.py --config-name T_pushing settings.train_mode='ct_dyn'
```
- Continuous-time controller (ct_ctl) for T pushing task:
```bash
python train.py --config-name T_pushing settings.train_mode='ct_ctl'
```
- Discrete-time dynamics (dt_dyn) for quadrotor task:
```bash
python train.py --config-name quadrotor settings.train_mode='dt_dyn'
```
- Continuous-time controller (ct_ctl) for quadrotor task:
```bash
python train.py --config-name quadrotor settings.train_mode='ct_ctl'
```

#### Regular Training
- Discrete-time dynamics (dt_dyn) for T pushing task:
```bash
python train.py --config-name T_pushing settings.train_mode='dt_dyn' train_dt_dyn.reach.mode='none' train_dt_dyn.wandb.run_name='regular'
```
- Continuous-time dynamics (ct_dyn) for T pushing task:
```bash
python train.py --config-name T_pushing settings.train_mode='ct_dyn' train_ct_dyn.reach.mode='none' train_ct_dyn.wandb.run_name='regular'
```
- Continuous-time controller (ct_ctl) for T pushing task:
```bash
python train.py --config-name T_pushing settings.train_mode='ct_ctl' train_ct_ctl.reach.mode='none' train_ct_ctl.wandb.run_name='regular'
```
- Discrete-time dynamics (dt_dyn) for quadrotor task:
```bash
python train.py --config-name quadrotor settings.train_mode='dt_dyn' train_dt_dyn.reach.mode='none' train_dt_dyn.wandb.run_name='regular'
```
- Continuous-time controller (ct_ctl) for quadrotor task:
```bash
python train.py --config-name quadrotor settings.train_mode='ct_ctl' train_ct_ctl.reach.mode='none' train_ct_ctl.wandb.run_name='regular'
```

### Planning and Execution

#### T pushing
- Reachability-aware MPC (Gradient refinement enabled) with certified neural dynamics and controllers under large disturbances:
```bash
python planning/T_pushing/plan.py testing.mode='certified' planning.disturbance.init=0.05 planning.disturbance.inter=0.015 planning.reach_in_obj.enable=True planning.refinement.enable=True planning.refinement.reach_in_obj.enable=True
```

- Reachability-aware MPC (Gradient refinement disabled) with certified neural dynamics and controllers under large disturbances:
```bash
python planning/T_pushing/plan.py testing.mode='certified' planning.disturbance.init=0.05 planning.disturbance.inter=0.015 planning.reach_in_obj.enable=True planning.refinement.enable=False planning.refinement.reach_in_obj.enable=False
```

- Regular MPC with certified neural dynamics and controllers under large disturbances:
```bash
python planning/T_pushing/plan.py testing.mode='certified' planning.disturbance.init=0.05 planning.disturbance.inter=0.015 planning.reach_in_obj.enable=False planning.refinement.enable=False planning.refinement.reach_in_obj.enable=False
``` 

- Regular MPC with regular neural dynamics and controllers under large disturbances:
```bash
python planning/T_pushing/plan.py testing.mode='regular' planning.disturbance.init=0.05 planning.disturbance.inter=0.015 planning.reach_in_obj.enable=False planning.refinement.enable=False planning.refinement.reach_in_obj.enable=False
```

- We set `planning.disturbance.init=0.02 planning.disturbance.inter=0.005` for small disturbances and `planning.disturbance.type='none'` for no disturbances.

#### Quadrotor
- Reachability-aware MPC (Gradient refinement enabled) with certified neural dynamics and controllers under large disturbances:
```bash
python planning/quadrotor/plan.py testing.mode='certified' planning.disturbance.init=0.3 planning.disturbance.inter=0.02 planning.reach_in_obj.enable=True planning.refinement.enable=True planning.refinement.reach_in_obj.enable=True
```

- Reachability-aware MPC (Gradient refinement disabled) with certified neural dynamics and controllers under large disturbances:
```bash
python planning/quadrotor/plan.py testing.mode='certified' planning.disturbance.init=0.3 planning.disturbance.inter=0.02 planning.reach_in_obj.enable=True planning.refinement.enable=False planning.refinement.reach_in_obj.enable=False
```

- Regular MPC with certified neural dynamics and controllers under large disturbances:
```bash
python planning/quadrotor/plan.py testing.mode='certified' planning.disturbance.init=0.3 planning.disturbance.inter=0.02 planning.reach_in_obj.enable=False planning.refinement.enable=False planning.refinement.reach_in_obj.enable=False
```

- Regular MPC with regular neural dynamics and controllers under large disturbances:
```bash
python planning/quadrotor/plan.py testing.mode='regular' planning.disturbance.init=0.3 planning.disturbance.inter=0.02 planning.reach_in_obj.enable=False planning.refinement.enable=False planning.refinement.reach_in_obj.enable=False
```

- We set `planning.disturbance.init=0.1 planning.disturbance.inter=0.005` for small disturbances and `planning.disturbance.type='none'` for no disturbances.

---

## Citation

```bibtex
@inproceedings{shen2026diffreach,
  title={Parallel Differentiable Reachability for Learning and Planning with Certified Neural Dynamics and Controllers},
  author={Keyi Shen and Glen Chou},
  booktitle={Proceedings of Robotics: Science and Systems (RSS)},
  year={2026}
}