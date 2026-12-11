# diff_rl_safe

![Recorded unicycle navigation](docs/demo.gif)

A JAX testbed for robot navigation through moving crowds, building on [DiffCVaR](https://arxiv.org/abs/2605.21257). Try the [interactive CrowdNav Playground](https://anonymousroboticsfan123.github.io/crowdnav-playground/) for a browser-based demonstration.

## Prerequisites

- **Virtual environment:** Micromamba or Conda.
- **GPU:** Linux and an NVIDIA GPU with a working driver. CUDA-enabled JAX is installed by GPU setup.
- **W&B (optional):** your own account for online training logs.

## Getting Started

Install and verify environments:

```bash
bash scripts/setup.sh --device cpu
bash scripts/setup.sh --device cuda
```

This will creates `diffrl` from `environment.yml` 

**Use W&B:** run this in your terminal, then enter your own API key:

```bash
micromamba run -n diffrl wandb login
```

## Quick Start

Use the same launcher to select a method and robot:

```bash
# Run a CBF controller without training
bash scripts/run_local.sh cbf unicycle --device cpu --visualize

# Run a short PPO + safety-filter training session
bash scripts/run_local.sh ppo_filter unicycle --device cpu trainer.total_timesteps=1024
```

### Analytic or MuJoCo environment

The robot is advanced by its analytic model (default) or by MuJoCo MJX. Crowd motion, reward,
observation and termination are the same code in both cases; only the robot step differs.
In MuJoCo the humanoid is a walking Unitree G1 by default (see below).

```bash
# Analytic robot model (default)
bash scripts/run_local.sh ppo humanoid --device cpu

# MuJoCo MJX robot physics
DIFFRL_ENV=diffrl_mjx bash scripts/run_local.sh ppo humanoid --device cpu env=mujoco_social_nav
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `env` | `crowd_dyn_var_num_env` | `mujoco_social_nav` keeps the same task and advances the robot with MuJoCo MJX. |
| `env.simulation.humanoid_body` | `g1` | Body of `robot=humanoid` in MuJoCo. `g1`: a walking Unitree G1 that follows the reduced model through a frozen velocity tracker. `reduced`: the reduced model itself, identical to the analytic environment. |
| `env.simulation.physics_dt` | `null` | Reduced bodies only: upper bound on the MuJoCo timestep [s]. `null` uses `robot.max_integration_dt`, which reproduces the analytic model; `env.dt` stays the control period. |
| `env.render.width`, `env.render.height` | `960`, `720` | Size of MuJoCo videos written by `--visualize`. |
| `env.render.unicycle_model` | `data/assets/pal_tiago/tiago.xml` | PAL TIAGo MJCF drawn for the unicycle (display only); a simple wheeled base is drawn if the file is missing. |
| `env.render.quadrotor_model` | `data/assets/skydio_x2/x2.xml` | Skydio X2 MJCF drawn for the quadrotor (display only); a simple X-frame is drawn if the file is missing. |
| `env.render.humanoid_model` | `data/assets/unitree_g1/g1.xml` | Unitree G1 MJCF. Its mesh folder is used to draw the walking G1 (a capsule skeleton is drawn without it); the reduced humanoid is drawn with this model (or a simple figure). |
| `DIFFRL_ENV` | `diffrl` | Micromamba environment used by the launcher. |

All five robots run in MuJoCo MJX. Except for the walking G1, each is the same reduced model
as in the analytic environment, set up so that MuJoCo reproduces the analytic step (to float
rounding; see `tests/test_mjx_robots.py`):

| Robot | MuJoCo model |
| --- | --- |
| `single_integrator` | Body on planar slide joints moved by the saturated velocity command. |
| `unicycle` | Planar slides and a yaw hinge moved by `[v cos θ, v sin θ, ω]`. |
| `double_integrator` | Unit mass pushed by x/y force motors, RK4 (exact for a held acceleration). |
| `humanoid` | Walking Unitree G1 (default) or the reduced model on planar joints (`humanoid_body=reduced`). |
| `quadrotor` | Free body with the robot's mass under gravity; the thrust force along the body z axis and the body rates as its angular velocity, RK4. |

MuJoCo needs `mujoco` and `mujoco-mjx`, which `environment.yml` does not install, so point
`DIFFRL_ENV` at an environment that has them (tested with mujoco 3.11.0, mujoco-mjx 3.11.0 and
jax 0.6.0).
MuJoCo runs are saved under `outputs/mujoco_social_nav/runs/` with `-mjx` in their run name (`-mjx-g1` for the walking G1),
and `eval` reloads them without extra flags.

With `--visualize`, MuJoCo runs are rendered by MuJoCo as a 3-D replay with a top-down inset
(headless through EGL on Linux); the analytic environment keeps the 2-D plot. Robots are drawn
from MuJoCo Menagerie models where available, for display only (the physics stays the reduced
model): the unicycle as PAL TIAGo, a differential-drive robot, in its home pose; the quadrotor as
the Skydio X2 at its simulated height and attitude. Without those files the unicycle is a wheeled
base with a heading nose and the quadrotor a simple X-frame. The single and double integrator
are a round base. The G1 meshes, TIAGo and the Skydio X2 are not shipped with the repository:
copy a Unitree G1 MJCF together with its `assets/` folder to `data/assets/unitree_g1/`, and fetch
TIAGo and the Skydio X2 (both Apache-2.0, pinned Menagerie commit) with

```bash
sha=526cc497b73413ecd990200b926be9357c6e6b26
for robot in skydio_x2 pal_tiago; do
  gh api "repos/google-deepmind/mujoco_menagerie/git/trees/$sha?recursive=1" --jq '.tree[] | select(.type=="blob") | .path' \
    | grep -E "^$robot/((x2|tiago)\.xml|LICENSE|assets/.*)$" | while read -r path; do
      mkdir -p "data/assets/$(dirname "$path")"
      curl -sSfL "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/$sha/$path" -o "data/assets/$path"
    done
done
```

If MuJoCo cannot open an OpenGL context, the 2-D plot is used.

#### Walking humanoid (Unitree G1)

With `env=mujoco_social_nav robot=humanoid` the reduced humanoid model is carried by a simulated
Unitree G1 (29 joints, foot-floor contacts) instead of being integrated directly:

```
policy / CBF-QP, every env.dt = 0.1 s:   action [a_f, a_l, ω]            (unchanged)
reduced model:                           v_f, v_l ← v + a·dt             (velocity command)
frozen velocity tracker, 50 Hz:          [v_f, v_l, ω] → 29 joint targets
joint PD and MuJoCo MJX physics, 500 Hz
```

- The robot state seen by policies, the safety filter and the reward stays
  `[x, y, yaw, v_f, v_l]`: position and yaw are measured on the walking body, `v_f, v_l` are the
  commanded velocities. The world velocity in the observation is the body's mean velocity over
  the control step. Methods, observations and rewards need no change.
- The tracker follows a command only approximately (about 80–90 % of a steady command, with
  some lag), so the body does not land exactly where the reduced model predicts.
- The robot can fall (pelvis below 0.45 m). A fall ends the episode as its own outcome with the
  collision penalty; it is reported as `fall_rate` (`train/fall_rate`, `charts/eval_fall_rate`,
  status `fall` for the CBF controller, `..._fall.mp4` videos).
- The tracker was trained for forward speeds in [-1, 2] m/s, lateral speeds in [-1, 1] m/s and
  yaw rates in [-1, 1] rad/s. The commanded velocity saturates at these ranges (the applied
  action reported by the environment is then smaller than the requested one), and
  `robot.omega_max` of the humanoid is 1.0 rad/s in every environment.
- `barriernet_sim` (`trainer.reward_loss`) differentiates the robot step and is rejected for
  the walking G1; use `env.simulation.humanoid_body=reduced` for it.
- Videos show the simulated joints at 50 frames per second.
- The model and the tracker weights come from DODGER (arXiv 2609.38873); see
  [`env/mjx_env/assets/g1/NOTICE.md`](env/mjx_env/assets/g1/NOTICE.md).

Speed: one control step is 50 physics steps with contacts. Measured with 64-bit floats on one
RTX 6000 Ada, environment step only:

| Environments | Time per control step | Environment steps per second |
| --- | --- | --- |
| 16 | 0.11 s | 150 |
| 256 | 0.18 s | 1,400 |
| 1024 | 0.41 s | 2,500 |
| 4096 | 1.5 s | 2,800 |

On 6 CPU cores one environment takes about 30 ms per control step and 16 take about 0.3 s. So
run single-episode controller evaluations and videos on the CPU, and when training on a GPU
raise `trainer.num_envs` (for example 256–1024, scaling `trainer.timesteps_per_batch` with it):
with the launcher's default of 16 environments the environment alone limits training to about
150 steps per second, where the analytic humanoid trains at about 1,100.
Evaluation steps all its episodes as one batch.

#### MuJoCo on the Matilda cluster

`scripts/run_matilda.sh` activates the Conda environment named by `DIFFRL_ENV` (default
`diffrl`), so MuJoCo runs need an environment with MuJoCo MJX, for example `diffrl_mjx`:

```bash
DIFFRL_ENV=diffrl_mjx bash scripts/run_matilda.sh ppo humanoid env=mujoco_social_nav
```

JAX 0.5 changed its default random-number generation (`jax_threefry_partitionable`), so the
same seed gives different crowds under `environment.yml`'s JAX 0.4.35 and the tested MuJoCo
setup's JAX 0.6.0. Train and evaluate runs you want to compare in the same environment.

### Methods

| Method / launcher selector                                              | How it works                                                                                                        |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| [CBF controller](scripts/run_cbf.sh) — `cbf`                            | PID nominal controller + CBF safey filter                                                                           |
| [PPO](scripts/run_ppo.sh) — `ppo`                                       | standard RL                                                                                                         |
| [PPO + safety filter](scripts/run_ppo.sh) — `ppo_filter`                | standard RL + CBF safey filter during both training and testing time                                                |
| [CBF-RL](scripts/run_cbf_rl.sh) — `cbf_rl`                              | training time: standard RL + CBF safey filter + CBF-aware penalties in reward.test time: without CBF safety filter |
| [PPO + differentiable CBF-QP](scripts/run_barriernet.sh) — `barriernet` | standard RL + differentiable CBF-QP layer for both training and testing time                                        |

### Robots

All five methods support all five robot models.

| Robot selector | Physical control input |
| --- | --- |
| [single_integrator](env/robots/single_integrator.py) | `u = [v_x, v_y]ᵀ ∈ ℝ²` |
| [unicycle](env/robots/unicycle.py) | `u = [v, ω]ᵀ ∈ ℝ²` |
| [double_integrator](env/robots/double_integrator.py) | `u = [a_x, a_y]ᵀ ∈ ℝ²` |
| [humanoid](env/robots/humanoid.py) | `u = [a_f, a_l, ω]ᵀ ∈ ℝ³` |
| [quadrotor](env/robots/quadrotor.py) | `u = [ω_x, ω_y, ω_z, ν]ᵀ ∈ ℝ⁴` |

Here, `(v_x, v_y)` and `(a_x, a_y)` are world-frame velocities and accelerations; `v` is forward speed and `ω` is yaw rate. Humanoid inputs satisfy `a_f = dv_f/dt` and `a_l = dv_l/dt` for body-frame forward/lateral velocities. Quadrotor inputs are body angular rates and `ν = dT/dt`, where `T` is thrust.

### Policies

GNN is the default.

| Architecture | PPO, PPO + filter, CBF-RL | Differentiable CBF-QP |
| --- | --- | --- |
| GNN (interaction graph) | `model=ppo_gnn` | `model=barriernet_gnn` |
| MLP (vector features) | `model=ppo_mlp` | `model=barriernet_mlp` |

## Evaluation

```bash
RUN_DIR="outputs/crowd_dyn_var_num_env/runs/<run>"
bash scripts/run_local.sh eval "$RUN_DIR" --device cpu \
  --checkpoint "$RUN_DIR/ckpt_<step>.pkl" --seeds 100,200 --episodes 50 --visualize

# The same run on the walking G1 (MuJoCo), with a larger safety margin
DIFFRL_ENV=diffrl_mjx bash scripts/run_local.sh eval "$RUN_DIR" --device cpu \
  env=mujoco_social_nav env.safety_margin=0.08 --seeds 100 --episodes 50 --visualize
```

Evaluation starts from the run's saved configuration, so a run is evaluated with what it was
trained with. `key=value` arguments change it for this evaluation only: `env=NAME` evaluates in
another environment from `config/env` and, unlike `env=` in training, keeps the run's task
settings (crowd, workspace, episode length, robot limits); other keys change single settings.
Such evaluations are written to `RUN_DIR/eval_<env>__<settings>/`, next to the run's own results.

## Parameters

Defaults below are for `scripts/run_local.sh`. Append Hydra overrides as `key=value`; set `CPU_THREADS` before the command. Evaluation uses the saved run configuration, the `--...` options below and `key=value` changes (see Evaluation).

| Parameter | Default | Purpose |
| --- | --- | --- |
| `--device` | `cpu` | Select `cpu` or `cuda`. |
| `CPU_THREADS` | CPU: `4`; CUDA: `8` | CPU thread limit. |
| `seed` | `0` | Training/controller random seed. |
| `trainer.total_timesteps` | `15000000` | Target training steps per run. |
| `trainer.num_envs` | CPU: `4`; CUDA: `16` | Parallel simulation environments. |
| `trainer.timesteps_per_batch` | CPU: `1024`; CUDA: `4096` | Total transitions collected per PPO iteration. |
| `trainer.lr` | `0.0001` | PPO learning rate. |
| `env.humans.num_humans` | `30` | Number of moving obstacles. |
| `env.max_steps` | `400` | Maximum control steps per episode. |
| `env.safety_margin` | `0.05` | Extra obstacle clearance. |
| `controller.qp_obs_top_k` | `5` | Obstacles considered by the CBF controller. |
| `controller.slack_weight` | `10.0` | Controller obstacle slack penalty; `0` selects hard constraints. |
| `trainer.safety_filter.qp_obs_top_k` | `5` | PPO + filter obstacle count; CBF-RL instead uses one minimum-clearance obstacle. |
| `trainer.safety_filter.slack_weight` | `10.0` | PPO + filter / CBF-RL obstacle slack penalty. |
| `model.actor.qp_obs_top_k` | `5` | BarrierNet obstacle count. |
| `model.actor.qp_slack_weight` | `10.0` | BarrierNet obstacle slack penalty. |
| `--seeds` | RL: `100,200,...,1000`; CBF: `seed` | Evaluation base seeds, separated by commas. |
| `--episodes` | RL: `50`; CBF: `1` | Episodes per base seed. |
| `--checkpoint` | All saved checkpoints | Evaluate one specified RL checkpoint. |
| `--visualize` | Off | Save evaluation videos. |
| `env=NAME`, `key=value` | The run's saved settings | Evaluation only: another environment (e.g. `env=mujoco_social_nav`) or changed settings (e.g. `env.safety_margin=0.08`). |

For example, change the crowd size and training budget:

```bash
bash scripts/run_local.sh ppo_filter unicycle --device cpu \
  env.humans.num_humans=20 trainer.total_timesteps=1000000
```

## Config

YAML files under `config/` are grouped by purpose:

| Config | Location | What it controls |
| --- | --- | --- |
| Robot | [config/robot/](config/robot/) | Robot size, input/state limits, goal settings, and robot-specific reward scales. |
| Policy | [config/model/](config/model/) | GNN/MLP architecture, observation history, exploration, and BarrierNet QP settings. |
| Environment | [config/env/](config/env/) | Crowd motion, workspace, time step, episode length, shared rewards, and the robot-physics backend. |
| Controller | [config/controller/cbf_qp.yaml](config/controller/cbf_qp.yaml) | Nominal-control gains, CBF gains, and controller QP settings. |
| PPO trainer | [config/trainer/ppo.yaml](config/trainer/ppo.yaml) | Training budget, PPO updates, learning rate, and fixed safety-filter settings. |
| Shared | [config/base.yaml](config/base.yaml) | Random seed, device, W&B, and output settings. |
| RL entry | [config/config.yaml](config/config.yaml) | Combines robot, environment, controller, policy, and trainer configs. |
| Controller entry | [config/config_controller.yaml](config/config_controller.yaml) | Combines robot, environment, and controller configs for runs without RL. |

## Proposed future work

**Quadrotor on a real body: Skydio X2 + rate controller.** The same idea as the walking G1,
for the quadrotor: the reduced model stays the interface, and a real body follows it.

```
policy / CBF-QP, every env.dt:   action [ω_x, ω_y, ω_z, dT/dt]    (unchanged)
reduced model:                   T ← T + (dT/dt)·dt                (collective thrust command)
body-rate controller + mixer:    [ω_cmd, T] → 4 rotor thrusts      (classic control, e.g. a PID rate loop)
MuJoCo MJX:                      Skydio X2 rigid body (mass, inertia, rotor forces and yaw torques)
```

- The X2 of MuJoCo Menagerie is a free body of 1.325 kg with four thrust motors (0–13 N each,
  with yaw torque), so attitude follows from torques and inertia instead of being set directly.
- Needed: a rate controller and mixer (Menagerie ships none) and its tuning; the X2's mass and
  rotor limits in place of, or matched to, `config/robot/quadrotor.yaml`; simulator state
  carried in `JaxSocialNavState.sim` as for the G1; and an outcome for losing control.
- Expected gap to the reduced model: short lags in body rate and thrust, and saturation of
  single rotors. As with the G1, the intended use is training on the reduced model and
  evaluating on the X2 (`env=mujoco_social_nav` in evaluation).

**Unicycle on a real body: TIAGo with driven wheels.** TIAGo's base is a differential drive, so
its kinematics are the unicycle model exactly; only the inner controller and the physics change.

```
policy / CBF-QP:          action [v, ω]                                  (unchanged)
wheel-speed mapping:      ω_R,L = (v ± ω W/2) / r                         (W ≈ 0.40 m wheel track)
MuJoCo MJX:               TIAGo base with wheel velocity actuators, casters, wheel–floor friction
```

- Menagerie's TIAGo moves its base through a free joint and has no wheel actuators; they, the
  wheel radius and motor limits have to be added. Expected gaps to the reduced model: wheel
  slip, motor saturation and acceleration limits. TIAGo's real top speed (about 1 m/s) is below
  the unicycle's `v_max` of 1.2 m/s.
- Intended use as for the G1: train on the reduced model, evaluate on TIAGo.

## Project Structure

```text
diff_rl_safe/
├── config/             # Experiment settings and robot limits
├── controller/         # CBF controller and fixed safety filter
├── env/                # Robot dynamics (analytic, MuJoCo MJX, walking G1), crowds, rewards, rendering
├── model/              # GNN/MLP policies and differentiable CBF-QP
├── solver/jax_qpth/    # Differentiable QP solver
├── trainer/            # Shared PPO training and evaluation
├── scripts/            # Local/HPC launchers and evaluation entry points
├── tests/              # pytest suite: analytic regression, MuJoCo parity (all robots), walking G1
└── utils.py            # Device and checkpoint utilities
```

Run the tests with `micromamba run -n <env> python -m pytest tests` (CPU; the MuJoCo tests need MuJoCo MJX).
