"""env=mujoco_social_nav: every reduced robot advanced by MuJoCo MJX behaves like its analytic model.

The humanoid's MuJoCo-specific checks are in test_mjx_humanoid.py (reduced body) and
test_mjx_walking_g1.py (the default walking G1); here it runs with the reduced body.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import ROBOTS, build_env, random_actions, rollout

pytest.importorskip("mujoco.mjx", reason="env=mujoco_social_nav needs MuJoCo MJX")

COMMON = ("env.humans.num_humans=6",)
MUJOCO = ("env=mujoco_social_nav", "env.simulation.humanoid_body=reduced")
# Single integrator and unicycle states are float32: MuJoCo's float64 step may round differently.
STEP_TOLERANCE = dict(single_integrator=1e-6, unicycle=1e-6)


def environments(robot_type):
    _, robot, env, analytic = build_env(f"robot={robot_type}", *COMMON)
    return robot, env, analytic, build_env(f"robot={robot_type}", *COMMON, *MUJOCO)[3]


def valid_states(robot, env, env_cfg):
    """Reachable robot states (and their dtype) from a short analytic rollout."""
    return jnp.asarray(rollout(env, env_cfg, robot, steps=15, batch=4)["robot_state"].reshape(-1, robot.state_dim))


def control_step(env_cfg):
    return jax.jit(jax.vmap(lambda x, u: env_cfg.robot_step(env_cfg, x, u)))


def test_every_robot_is_available_in_mujoco():
    from env.mjx_env import SUPPORTED_ROBOTS

    assert set(SUPPORTED_ROBOTS) == set(ROBOTS)


@pytest.mark.parametrize("robot_type", ROBOTS)
def test_same_substeps_and_control_step_as_the_analytic_model(robot_type):
    robot, env, analytic, mujoco = environments(robot_type)
    assert mujoco.integration_steps == analytic.integration_steps
    states = valid_states(robot, env, analytic)
    actions = random_actions(robot, 1, states.shape[0], 11)[0].astype(states.dtype)
    for expected, value in zip(control_step(analytic)(states, actions), control_step(mujoco)(states, actions)):
        assert value.dtype == expected.dtype and value.shape == expected.shape
        np.testing.assert_allclose(np.asarray(value, np.float64), np.asarray(expected, np.float64),
                                   rtol=0., atol=STEP_TOLERANCE.get(robot_type, 1e-9))


@pytest.mark.parametrize("robot_type", [r for r in ROBOTS if r != "humanoid"])  # humanoid: test_mjx_humanoid.py
def test_environment_rollout_matches_the_analytic_model(robot_type):
    """Same seeds and actions through the whole task, with rejected and accepted steps and boundary clipping."""
    robot, env, analytic, mujoco = environments(robot_type)
    expected = rollout(env, analytic, robot, steps=40, reject_probability=0.3)
    value = rollout(env, mujoco, robot, steps=40, reject_probability=0.3)
    tolerance = 1e-4 if robot_type in STEP_TOLERANCE else 1e-6  # float32 rounding can accumulate
    for name in expected:
        assert value[name].dtype == expected[name].dtype, name
        np.testing.assert_allclose(value[name].astype(np.float64), expected[name].astype(np.float64),
                                   rtol=0., atol=tolerance, err_msg=name)


@pytest.mark.parametrize("robot_type", ["double_integrator", "quadrotor"])
def test_gradient_through_mujoco_matches_the_analytic_model(robot_type):
    """Force-driven bodies: derivatives of the state after three control steps w.r.t. the actions."""
    robot, env, analytic, mujoco = environments(robot_type)
    state = valid_states(robot, env, analytic)[5]
    actions = random_actions(robot, 3, 1, 12)[:, 0].astype(state.dtype)

    def jacobian(env_cfg):
        def run(actions):
            x = state
            for u in actions:
                x = env_cfg.robot_step(env_cfg, x, u)[0]
            return x
        return np.asarray(jax.jit(jax.jacrev(run))(actions))

    expected, value = jacobian(analytic), jacobian(mujoco)
    assert np.abs(expected).max() > 1e-3
    np.testing.assert_allclose(value, expected, rtol=0., atol=1e-8)


def test_quadrotor_falls_freely_without_thrust_and_hovers_at_hover_thrust():
    robot, env, analytic, mujoco = environments("quadrotor")
    step = control_step(mujoco)
    hover = robot.hover_state(jnp.array([1., 2., robot.altitude]))
    falling = hover.at[15].set(0.)
    states = jnp.stack([hover, falling])
    for _ in range(3):
        states, *_ = step(states, jnp.zeros((2, 4)))
    time = 3 * mujoco.dt
    np.testing.assert_allclose(np.asarray(states[0]), np.asarray(hover), atol=1e-12)
    np.testing.assert_allclose(float(states[1, 2]), robot.altitude - 0.5 * robot.gravity * time**2, atol=1e-12)
    np.testing.assert_allclose(float(states[1, 5]), -robot.gravity * time, atol=1e-12)
