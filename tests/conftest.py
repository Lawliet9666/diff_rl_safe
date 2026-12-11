"""Shared test setup: CPU JAX with 64-bit floats and Hydra configs composed from ./config."""
import math
import os
import sys
from pathlib import Path

# Must be set before JAX is imported anywhere.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("WANDB_MODE", "disabled")
# Random numbers as in JAX >= 0.5 (the reference data was recorded so); older JAX defaults differ.
os.environ.setdefault("JAX_THREEFRY_PARTITIONABLE", "1")
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # Headless rendering; read when MuJoCo is imported.

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

OmegaConf.register_new_resolver("add", lambda *values: sum(values), replace=True)
OmegaConf.register_new_resolver("mul", lambda *values: math.prod(values), replace=True)

ROBOTS = ("single_integrator", "unicycle", "double_integrator", "humanoid", "quadrotor")


def compose_config(*overrides):
    """Compose the training config with CPU defaults plus the given Hydra overrides."""
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        return compose("config", overrides=["run_name=test", "device=cpu", *overrides])


def build_env(*overrides):
    """Return (config, robot, env, env_cfg) for the composed configuration."""
    from env import make_env
    from env.robots import make_robot

    config = compose_config(*overrides)
    robot = make_robot(config)
    env = make_env(config, robot=robot)
    return config, robot, env, env.config_from_omegaconf(config, robot=robot)


def random_actions(robot, steps, batch, seed):
    """Seeded actions uniformly inside the robot's input bounds, shape [steps, batch, control_dim]."""
    import jax
    import jax.numpy as jnp

    low, high = (jnp.asarray(bound, jnp.float64) for bound in robot.input_bounds())
    unit = jax.random.uniform(jax.random.PRNGKey(seed), (steps, batch, robot.control_dim), jnp.float64)
    return (low + unit * (high - low)).astype(jnp.float32)


def rollout(env, env_cfg, robot, *, steps=30, batch=4, seed=0, reject_probability=0.0):
    """Step the environment with seeded random actions; return per-step arrays as numpy.

    reject_probability > 0 marks random rows as rejected QP solves, which the environment
    rolls back to the previous state.
    """
    import jax
    import numpy as np

    state = env.reset_fn(env_cfg, jax.random.PRNGKey(seed), batch)
    actions = random_actions(robot, steps, batch, seed + 1)
    keys = jax.random.split(jax.random.PRNGKey(seed + 2), steps)
    rejected = jax.random.bernoulli(jax.random.PRNGKey(seed + 3), reject_probability, (steps, batch))

    def body(state, inputs):
        action, key, failed = inputs
        kwargs = dict(qp_failure=failed) if reject_probability > 0 else {}
        state, reward, done, metrics = env.step_fn(env_cfg, state, action, key, **kwargs)
        return state, dict(robot_state=state.robot_state, robot_vel=state.robot_vel,
                           robot_action=state.robot_action, human_positions=state.human_positions,
                           observation=env.observe_fn(env_cfg, state), reward=reward, done=done,
                           physical_state_limit=metrics["physical_state_limit"])

    _, record = jax.jit(lambda s: jax.lax.scan(body, s, (actions, keys, rejected)))(state)
    return {name: np.asarray(value) for name, value in record.items()}
