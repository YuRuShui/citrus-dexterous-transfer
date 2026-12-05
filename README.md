# Dexterous citrus transfer with Burgers-v2

This repository contains the simulation and control code used in the six-method citrus-transfer study. The RM63-B arm follows a fixed task trajectory while the RH56 hand controls grasping and retention. The environment takes 25 MuJoCo steps per 50 ms control action. Burgers-v2 computes a time-dependent deformation proxy from simulated contact loads.

## Setup

Use Python 3.12. The study used Python 3.12.13 and the PyTorch 2.11.0 CUDA 12.8 build. The commands below install the pinned direct dependencies. Choose the PyTorch wheel appropriate for your platform. The reference checks used Linux and CPU execution. The asset adapter uses symbolic links in a temporary directory on Linux.

```console
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Obtain and prepare the robot assets

Request the model files and applicable terms for local conversion and use from the corresponding manufacturers.

| Device used in the study | Manufacturer source | Files used by the combined MJCF |
|---|---|---|
| RealMan **RM63-B** six-axis arm | [RealMan model catalog](https://github.com/RealManRobot/rm_models) | Seven `rm_*.STL` link meshes |
| Inspire Robots **RH56DFX-R** right hand | [Inspire Robots RH56DFX](https://en.inspire-robots.com/product/rh56dfx/) | 35 `RH56_*.STL` meshes, including finger, pad and rubber components |
| RealSense **D435i** depth camera | [RealSense product support](https://www.realsenseai.com/support/) | Nine `d435i_0.obj` through `d435i_8.obj` camera meshes |
| Camera mount used in the study | Request the authorized export from the study authors or relevant rights holder | `camera_link_zqm_v2.obj` |

For local preparation, resolve URDF mesh references to the permitted manufacturer files and import the URDF into MuJoCo. Export the required per-link arm and hand geometry in STL and the camera and mount components in OBJ. Preserve the link-local frames, coordinate handedness, scale and component boundaries. Assemble the arm, mount, camera and right hand as an MJCF include called `robot_system.xml`, with `meshdir="assets"`. The study include also defines the mount transforms, named joints and bodies, actuators, contact geometry and coupled hand joints. A generic URDF-to-MJCF export requires the study-specific transforms and joint definitions to reproduce the scene. The archived workflow does not identify every conversion setting. For the frozen scene, obtain the exact authorized exports and the assembled include. [MuJoCo model loading and conversion](https://mujoco.readthedocs.io/en/stable/modeling.html) · [Third-party notices](THIRD_PARTY_NOTICES.md)

Place the assembled include beside the mesh directory and retain the case-sensitive filenames shown in the [mesh file list](docs/mesh_manifest.json).

```text
robot-assets/
├── robot_system.xml
└── assets/
    ├── rm_*.STL
    ├── RH56_*.STL
    ├── d435i_0.obj … d435i_8.obj
    └── camera_link_zqm_v2.obj
```

```console
export CITRUS_MESH_DIR=/path/to/robot-assets/assets
python -c "from simulation_runtime import make_burgers_v2_env; env = make_burgers_v2_env('train'); env.reset(seed=10); env.close()"
```

`paper.py train` and `paper.py evaluate` also accept `--mesh-dir`. Both forms take the directory holding the meshes and locate `robot_system.xml` in its parent. The observer collection commands use the environment variable.

## Controllers and observations

| CLI name | Observation size | Policy and control |
|---|---:|---|
| FFC | 89 | Rule-based force feedback using six contact flags |
| D-PPO | 94 | Feedforward PPO with direct actions |
| R-PPO | 94 | Feedforward PPO with ordinary residual control |
| MR-PPO | 97 | Feedforward PPO with mechanics-aware residual control |
| L-R-PPO | 94 | Recurrent PPO with ordinary residual control |
| L-MR-PPO | 97 | Recurrent PPO with mechanics-aware residual control |

The task progresses through pregrasp, supported grasp verification, support removal, unsupported grasp verification, lift, transfer, hover, release and settling. Success and failure are terminal states.

The three MR risk components, in policy input order, are the rate of increase in estimated conservative irreversible deformation, finger load concentration and the rate of increase in estimated conservative compression load. The two rates use reference scales of 0.01 mm/s and 4 N/s.

The learning policies use 12 hand action components. The augmented observation includes five observer features and, in the two MR configurations, three risk features. The frozen five-member mechanics observer, including standardization and calibration, is under `observer/`. Training uses the original continuous joint sampler with its published marginal and frozen latent parameters and rejection constraints. [Sampler parameters](docs/fruit_sampler_config.json) · [Source provenance](docs/source_provenance.json)

## Train a new policy

```console
python paper.py train --method L-MR-PPO --seed 10 --device cpu --torch-threads 1 --smoke --output outputs/lmr-smoke
```

`--smoke` runs one rollout and a PPO update using the original rollout length of 2,048 controls and unchanged update hyperparameters. A full run uses seeds 10–19 and four consecutive stages of 262,144 control steps per seed. Remove `--smoke`, select the desired method, device, and seed, and supply a fresh output directory. Training uses the Immediate task rule. The curriculum changes reset options at the first reset in each stage and carries the model and optimizer forward. The output includes the monitor, stage checkpoints and final ZIP. [Feedforward and curriculum settings](docs/training_config.json) · [Recurrent settings](docs/recurrent_policy_config.json)

## Evaluate on supplied fruit

Create the `inputs/` directory and save the example below as `inputs/fruit.csv`, or supply your own CSV path. Use unique integer identifiers, mass in grams and diameters in millimetres. An optional `split` column selects the seed namespace (`validation` by default, or `test`).

```csv
sample_id,mass_g,axial_diameter_mm,radial_diameter_mm
881,181,63,73
```

```console
mkdir -p outputs
python paper.py evaluate --method FFC --fruit inputs/fruit.csv --output outputs/ffc.json
python paper.py evaluate --method L-MR-PPO --fruit inputs/fruit.csv --policy outputs/lmr-smoke/smoke_model.zip --device cpu --torch-threads 1 --output outputs/lmr.json
```

The evaluator runs all eight profiles by default. Use `--profiles P1 P8` to select a subset. The supplied policy ZIP must be compatible with the selected method's algorithm, observation space and action space. Each evaluation call uses one policy. Using the same fruit IDs and split labels across policies selects the same exogenous draws. Evaluation uses deterministic policy output and the common Continue rule. The JSON contains outcome, terminal reason, time of the first task decision, end-of-cycle deformation and deformation at the decision. Success rate uses all evaluated episodes. Mean successful completion time and mean final deformation use successful episodes, with null means when there are no successes.

| Paper label | Main change |
|---|---|
| P1 | Baseline |
| P2 | Random friction |
| P3 | Random friction and transfer disturbance |
| P4 | Random friction, transfer disturbance and initial pose |
| P5 | Random friction and initial pose |
| P6 | Low friction boundary |
| P7 | High friction boundary |
| P8 | Random friction and maximum preset transfer disturbance |

The three paper metrics use the following fields in the evaluation summary.

| Metric | JSON field | Episodes included |
|---|---|---|
| Task success rate (%) | `success_rate_percent` | All evaluated episodes |
| Mean cumulative irreversible deformation (mm) | `mean_successful_final_irreversible_deformation_mm` | Successful episodes, measured at the end of the final control cycle |
| Mean task completion time (s) | `mean_successful_completion_time_s` | Successful episodes, measured at the first success decision |

The episode field `irreversible_deformation_at_decision_mm` records deformation at the first task decision for analyses that end at that instant.

## Regenerate mechanics-observer training data and members

These commands use only simulator-generated fruit from the frozen joint sampler. Use a fresh working directory for the generated observer.

```console
export CITRUS_OBSERVER_WORKDIR=observer-work
python train_observer.py --collect fit
python train_observer.py --collect calibration
python train_observer.py --fit-and-freeze
python calibrate_observer.py
```

Collection alternates FFC and fixed close in four-episode blocks. Each block covers nominal conditions, low friction, high friction, and transfer disturbance once. The 576 fitting episodes comprise 288 episodes per controller and 72 per controller–profile combination. The 144 calibration episodes comprise 72 episodes per controller and 18 per combination. The fitting and calibration collections start from distinct simulator seeds. Fitting uses five independent member seeds, 40 epochs, and the original classification and regression losses. Calibration selects the probability threshold and conservative load allowance. For a newly calibrated observer, pass `--observer-dir observer-work/calibrated/models` to the training or evaluation command. The default uses the paper's frozen observer.

## Research materials and licensing

Run the public checks from the repository root after installation:

```console
python -m unittest discover -s tests -v
```

Without external geometry these checks load the frozen ensemble and verify the controller and profile registrations. With `CITRUS_MESH_DIR` set, the suite also resets and steps all six environment configurations. To exercise the full CLI, use the training and evaluation examples above. Supply authorized local assets before starting either command.

For the implementation of the paper's task and stability criteria see `hand_transfer_task.py`; for joint sampling see `joint_fruit_sampler.py`; for the load-to-deformation calculation see `burgers_mechanics.py`. The ordinary and MR residual execution rules are in `residual_ppo_wrapper.py` and `mechanics_aware_residual.py`. Evaluation outcomes and decision-time recording are in `paper_evaluate.py` and `evaluation/rules.py`.

The data statement describes the additional inputs required to reproduce the reported numbers. The citation file identifies the accompanying manuscript. [Data availability](DATA_AVAILABILITY.md) · [Citation](CITATION.cff)

This code package includes the observer weights and numerical method configurations. Contact the authors to request research data. The authors' code, documentation and frozen mechanics-observer weights use the MIT license. Third-party resources retain their applicable terms. [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
