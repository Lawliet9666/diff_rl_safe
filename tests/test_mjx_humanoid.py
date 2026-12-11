"""env=mujoco_social_nav with the reduced humanoid body: MuJoCo MJX must behave like the analytic model.

The default humanoid body, the walking G1, is covered by test_mjx_walking_g1.py.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from conftest import build_env, compose_config, rollout

pytest.importorskip("mujoco.mjx", reason="env=mujoco_social_nav needs MuJoCo MJX")

ANALYTIC = ("robot=humanoid", "env.humans.num_humans=6")
MUJOCO = (*ANALYTIC, "env=mujoco_social_nav", "env.simulation.humanoid_body=reduced")


def random_states(robot, batch, seed):
    """Reduced humanoid states [x, y, yaw, vf, vl] with speeds inside the limit."""
    keys = jax.random.split(jax.random.PRNGKey(seed), 3)
    xy = jax.random.uniform(keys[0], (batch, 2), jnp.float64, minval=-5., maxval=5.)
    yaw = jax.random.uniform(keys[1], (batch, 1), jnp.float64, minval=-jnp.pi, maxval=jnp.pi)
    velocity = jax.random.uniform(keys[2], (batch, 2), jnp.float64, minval=-0.7, maxval=0.7)
    return jnp.concatenate([xy, yaw, velocity], axis=1)


def random_actions(robot, batch, seed):
    low, high = (jnp.asarray(bound, jnp.float64) for bound in robot.input_bounds())
    return low + jax.random.uniform(jax.random.PRNGKey(seed), (batch, robot.control_dim), jnp.float64) * (high - low)


def control_step(env_cfg):
    return jax.jit(jax.vmap(lambda x, u: env_cfg.robot_step(env_cfg, x, u)))


def test_environment_name_selects_mujoco_and_keeps_the_task():
    from env import env_backend

    configs = compose_config(*ANALYTIC), compose_config(*MUJOCO)
    assert [env_backend(config) for config in configs] == ["jax", "mjx"]
    analytic, mujoco = (OmegaConf.to_container(config.env, resolve=True) for config in configs)
    assert "backend" not in mujoco
    assert (analytic.pop("scenario"), mujoco.pop("scenario")) == ("crowd_dyn_var_num_env", "mujoco_social_nav")
    assert mujoco.pop("simulation") == {"humanoid_body": "reduced", "physics_dt": None}
    assert set(mujoco.pop("render")) == {"width", "height", "humanoid_model", "quadrotor_model", "unicycle_model"}
    assert mujoco == analytic


def test_same_substeps_as_the_analytic_model():
    assert build_env(*MUJOCO)[3].integration_steps == build_env(*ANALYTIC)[3].integration_steps == 10


def test_control_step_matches_analytic_model():
    _, robot, _, analytic = build_env(*ANALYTIC)
    mujoco = build_env(*MUJOCO)[3]
    states, actions = random_states(robot, 64, 0), random_actions(robot, 64, 1)
    for expected, value in zip(control_step(analytic)(states, actions), control_step(mujoco)(states, actions)):
        assert value.dtype == expected.dtype
        np.testing.assert_allclose(np.asarray(value), np.asarray(expected), rtol=0., atol=1e-9)


def test_zero_action_keeps_a_resting_robot_still():
    env_cfg = build_env(*MUJOCO)[3]
    state = jnp.array([[1.5, -2.0, 0.7, 0., 0.]])
    next_state, velocity, applied, limit = control_step(env_cfg)(state, jnp.zeros((1, 3)))
    np.testing.assert_allclose(np.asarray(next_state), np.asarray(state), rtol=0., atol=1e-12)
    np.testing.assert_allclose(np.asarray(velocity), 0., atol=1e-12)
    assert not bool(limit[0]) and np.all(np.asarray(applied) == 0.)


def test_constant_forward_acceleration_from_rest():
    env_cfg = build_env(*MUJOCO)[3]
    step = control_step(env_cfg)
    state, acceleration, yaw = jnp.zeros((1, 5)).at[0, 2].set(0.5), 0.8, 0.5
    for _ in range(10):
        state, *_ = step(state, jnp.array([[acceleration, 0., 0.]]))
    time = 10 * env_cfg.dt
    distance, speed = 0.5 * acceleration * time**2, acceleration * time
    expected = [distance * np.cos(yaw), distance * np.sin(yaw), yaw, speed, 0.]
    np.testing.assert_allclose(np.asarray(state[0]), expected, rtol=0., atol=1e-9)


def test_speed_limit_flag_matches_analytic_model():
    _, robot, _, analytic = build_env(*ANALYTIC)
    mujoco = build_env(*MUJOCO)[3]
    fast = jnp.array([[0., 0., 0., robot.v_max - 0.05, 0.], [0., 0., 0., 0.2, 0.]])
    push = jnp.array([[robot.af_max, 0., 0.], [0., 0., 0.]])
    expected = control_step(analytic)(fast, push)[3]
    value = control_step(mujoco)(fast, push)[3]
    assert np.asarray(expected).tolist() == [True, False] == np.asarray(value).tolist()


@pytest.mark.parametrize("reject_probability", [0.0, 0.3])
def test_environment_rollout_matches_analytic_backend(reject_probability):
    """Same seeds and actions through the whole task, including rejected steps and boundary clipping."""
    records = []
    for overrides in (ANALYTIC, MUJOCO):
        _, robot, env, env_cfg = build_env(*overrides)
        records.append(rollout(env, env_cfg, robot, steps=40, reject_probability=reject_probability))
    analytic, mujoco = records
    for name, expected in analytic.items():
        assert mujoco[name].dtype == expected.dtype, name
        np.testing.assert_allclose(mujoco[name].astype(np.float64), expected.astype(np.float64),
                                   rtol=0., atol=1e-6, err_msg=name)


def test_gradient_through_mujoco_matches_analytic_model():
    _, robot, _, analytic = build_env(*ANALYTIC)
    mujoco = build_env(*MUJOCO)[3]
    state = random_states(robot, 1, 3)[0]
    actions = random_actions(robot, 3, 4)

    def final_state(env_cfg):
        def run(actions):
            x = state
            for u in actions:
                x = env_cfg.robot_step(env_cfg, x, u)[0]
            return x
        return jax.jit(jax.jacrev(run))(actions)

    expected, value = np.asarray(final_state(analytic)), np.asarray(final_state(mujoco))
    assert np.abs(expected).max() > 1e-3
    np.testing.assert_allclose(value, expected, rtol=0., atol=1e-9)


def test_coarser_physics_timestep_is_close_but_not_identical():
    _, robot, _, analytic = build_env(*ANALYTIC)
    coarse = build_env(*MUJOCO, "env.simulation.physics_dt=0.05")[3]
    assert coarse.integration_steps == 2
    states, actions = random_states(robot, 64, 5), random_actions(robot, 64, 6)
    error = np.abs(np.asarray(control_step(coarse)(states, actions)[0]) - np.asarray(control_step(analytic)(states, actions)[0]))
    assert 0. < error[:, :2].max() < 1e-3


def test_unknown_robot_type_is_rejected_clearly():
    from types import SimpleNamespace
    from env.mjx_env import make_mjx_robot_step

    with pytest.raises(ValueError, match="not available with env=mujoco_social_nav"):
        make_mjx_robot_step(SimpleNamespace(robot_type="hexapod"), 0.01, 10)
