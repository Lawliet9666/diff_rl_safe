"""env=mujoco_social_nav, robot=humanoid: a walking Unitree G1 carries the reduced state by default."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import ROOT, build_env, compose_config

mujoco = pytest.importorskip("mujoco.mjx", reason="env=mujoco_social_nav needs MuJoCo MJX") and pytest.importorskip("mujoco")

WALKING = ("robot=humanoid", "env.humans.num_humans=6", "env=mujoco_social_nav")
MESHES = ROOT / "data" / "assets" / "unitree_g1" / "g1.xml"


@pytest.fixture(scope="module")
def walking():
    """(env, env_cfg, two reset robots, jitted step); the step is compiled once for the module."""
    _, _, env, env_cfg = build_env(*WALKING)
    state = env.reset_fn(env_cfg, jax.random.PRNGKey(0), 2)
    step = jax.jit(lambda state, action, key, failed: env.step_fn(env_cfg, state, action, key, qp_failure=failed))
    return env, env_cfg, state, step


def run(walking, actions, state=None):
    """Hold each action [steps, 3] for one control step on both robots; no step is rejected."""
    _, _, start, step = walking
    state, fell = start if state is None else state, False
    for index, action in enumerate(np.asarray(actions, np.float32)):
        state, reward, done, metrics = step(state, jnp.tile(action, (2, 1)), jax.random.PRNGKey(index),
                                            jnp.zeros(2, bool))
        fell |= bool(np.any(np.asarray(metrics["fall"]) > .5))
    return state, reward, done, metrics, fell


def yaw_of(qpos):
    w, x, y, z = np.asarray(qpos)[..., 3:7].T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def test_walking_g1_is_the_default_humanoid_body_in_mujoco():
    from env import robot_body

    config, _, _, env_cfg = build_env(*WALKING)
    assert config.env.simulation.humanoid_body == "g1" and robot_body(config) == "g1"
    assert env_cfg.robot_sim is not None and env_cfg.integration_dt == pytest.approx(0.002)
    assert robot_body(compose_config("robot=humanoid")) == "reduced"            # analytic environment
    assert build_env(*WALKING, "env.simulation.humanoid_body=reduced")[3].robot_sim is None
    assert build_env("robot=humanoid")[3].robot_sim is None
    with pytest.raises(ValueError, match="humanoid_body must be g1 or reduced"):
        build_env(*WALKING, "env.simulation.humanoid_body=h1")
    with pytest.raises(ValueError, match="walking G1 runs at 0.002 s"):
        build_env(*WALKING, "env.simulation.physics_dt=0.01")


def test_model_and_tracker_fit_together():
    from env.mjx_env import g1_walking

    model = g1_walking.load_model()
    assert (model.nq, model.nv, model.nu, model.npair, model.nmesh) == (36, 35, 29, 5, 0)
    assert model.opt.timestep == g1_walking.PHYSICS_DT and model.body_mass.sum() == pytest.approx(33.341, abs=1e-3)
    np.testing.assert_array_equal(model.actuator_gainprm[:, 0], g1_walking.STIFFNESS)
    np.testing.assert_array_equal(model.actuator_biasprm[:, 1:3], -np.stack([g1_walking.STIFFNESS, g1_walking.DAMPING], 1))
    assert not model.dof_damping[6:].any()
    tracker = g1_walking.load_tracker(jnp.float64)
    assert tracker(jnp.zeros(98)).shape == (29,)


def test_reset_stands_the_robot_at_the_reduced_pose(walking):
    _, env_cfg, state, _ = walking
    sim, reduced = state.sim, np.asarray(state.robot_state)
    assert sim.qpos.shape == (2, 36) and sim.frames.shape == (2, 5, 36) and sim.qpos.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(sim.qpos)[:, :2], reduced[:, :2], atol=1e-12)
    np.testing.assert_allclose(np.asarray(sim.qpos)[:, 2], 0.785)
    np.testing.assert_allclose(yaw_of(sim.qpos), reduced[:, 2], atol=1e-9)
    assert not np.asarray(sim.qvel).any() and not reduced[:, 3:].any()


def test_stands_still_under_zero_action(walking):
    _, _, start, _ = walking
    state, _, done, metrics, fell = run(walking, np.zeros((20, 3)))
    assert not fell and not np.asarray(done).any()
    assert np.all(np.asarray(state.sim.qpos)[:, 2] > 0.72)
    drift = np.linalg.norm(np.asarray(state.robot_state)[:, :2] - np.asarray(start.robot_state)[:, :2], axis=1)
    assert drift.max() < 0.1 and not np.asarray(state.robot_state)[:, 3:].any()


def test_walks_where_the_reduced_model_points(walking):
    _, env_cfg, start, _ = walking
    actions = np.zeros((30, 3))
    actions[:10, 0], actions[:, 2] = 0.8, 0.5           # reach 0.8 m/s in 1 s, turn left throughout
    state, _, _, metrics, fell = run(walking, actions)
    before, after = np.asarray(start.robot_state), np.asarray(state.robot_state)
    assert not fell and np.all(np.asarray(state.sim.qpos)[:, 2] > 0.65)
    np.testing.assert_allclose(after[:, 3:], [[0.8, 0.]] * 2, atol=1e-9)        # commanded velocity: v += a dt
    np.testing.assert_allclose(after[:, :2], np.asarray(state.sim.qpos)[:, :2], atol=1e-9)   # measured position
    np.testing.assert_allclose(after[:, 2], yaw_of(state.sim.qpos), atol=1e-9)               # measured yaw
    moved = after[:, :2] - before[:, :2]
    distance = np.linalg.norm(moved, axis=1)
    assert np.all((distance > 1.0) & (distance < 2.1))  # the reduced model covers 2.0 m
    turned = (after[:, 2] - before[:, 2] + np.pi) % (2 * np.pi) - np.pi
    assert np.all((turned > 0.5) & (turned < 1.6))      # the reduced model turns 1.5 rad
    # Mean velocity over the last control step points along the body's forward axis.
    forward = np.stack([np.cos(after[:, 2]), np.sin(after[:, 2])], axis=1)
    assert np.all(np.sum(np.asarray(state.robot_vel) * forward, axis=1) > 0.4)
    assert not np.asarray(metrics["physical_state_limit"]).any()


def test_velocity_command_saturates_at_the_tracker_range(walking):
    from env.mjx_env.g1_walking import COMMAND_HIGH, COMMAND_LOW

    _, _, start, step = walking
    fast = start._replace(robot_state=start.robot_state.at[:, 3:].set(jnp.asarray([[1.9, 0.9], [-0.9, -0.9]])))
    push = jnp.asarray([[4.0, 2.0, 0.5], [-4.0, -2.0, -0.5]], jnp.float32)
    state, _, _, metrics = step(fast, push, jax.random.PRNGKey(0), jnp.zeros(2, bool))
    np.testing.assert_allclose(np.asarray(state.robot_state)[:, 3:], [COMMAND_HIGH[:2], COMMAND_LOW[:2]], atol=1e-12)
    np.testing.assert_allclose(np.asarray(metrics["applied_action"]), [[1.0, 1.0, 0.5], [-1.0, -1.0, -0.5]], atol=1e-6)
    assert np.asarray(metrics["physical_state_limit"]).all()     # still above the robot's own speed limit


def test_rejected_step_keeps_the_simulator_state(walking):
    _, _, start, step = walking
    action = jnp.tile(jnp.asarray([1.0, 0.0, 0.2], jnp.float32), (2, 1))
    state, _, done, metrics = step(start, action, jax.random.PRNGKey(0), jnp.asarray([True, False]))
    for name, before, after in zip(start.sim._fields, start.sim, state.sim):
        assert np.array_equal(np.asarray(after)[0], np.asarray(before)[0]), name
    assert not np.array_equal(np.asarray(state.sim.qpos)[1], np.asarray(start.sim.qpos)[1])
    assert np.asarray(done).tolist() == [1., 0.] and np.asarray(metrics["qp_failure"]).tolist() == [1., 0.]
    assert not np.asarray(metrics["fall"]).any()


def test_a_fall_ends_the_episode_as_its_own_outcome(walking):
    _, env_cfg, start, _ = walking
    lying = np.asarray(start.sim.qpos).copy()
    lying[0, 2], lying[0, 3:7] = 0.2, [np.sqrt(0.5), 0., np.sqrt(0.5), 0.]    # robot 0 lies face down
    state = start._replace(sim=start.sim._replace(qpos=jnp.asarray(lying)))
    state, reward, done, metrics, fell = run(walking, np.zeros((1, 3)), state)
    assert np.asarray(metrics["fall"]).tolist() == [1., 0.] and np.asarray(done).tolist() == [1., 0.]
    for name in ("success", "collision", "timeout"):
        assert not np.asarray(metrics[name]).any(), name
    assert float(reward[0]) == pytest.approx(env_cfg.collision_penalty / 10, abs=0.1)
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree_util.tree_leaves(state))


def test_differentiable_simulation_loss_is_rejected():
    from trainer.reward_loss import make_reward_loss

    overrides = ("model=barriernet_gnn", "trainer.safety_filter.enabled=false", "trainer.reward_loss.weight=0.1")
    with pytest.raises(ValueError, match="not available for the walking G1"):
        make_reward_loss(compose_config(*WALKING, *overrides))
    assert make_reward_loss(compose_config(*WALKING, *overrides, "env.simulation.humanoid_body=reduced")) is not None


@pytest.mark.parametrize("meshes", [True, False])
def test_video_shows_the_simulated_body_at_the_tracker_rate(walking, meshes):
    if meshes and not MESHES.is_file():
        pytest.skip("Unitree G1 meshes not installed under data/assets")
    try:  # Offscreen OpenGL is a property of the machine, not of this code.
        mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>"), 8, 8).close()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no offscreen OpenGL context: {error}")
    from env import frame_renderer
    from env.mjx_env import mjx_render

    overrides = ["env.render.width=480", "env.render.height=360"]
    if not meshes:
        overrides.append("env.render.humanoid_model=missing/g1.xml")
    env, env_cfg, start, _ = walking
    env_cfg = env_cfg._replace(render=build_env(*WALKING, *overrides)[3].render)
    assert frame_renderer(env_cfg) == (mjx_render.render_frame, 5)
    renderer = mjx_render._renderer(env_cfg)
    assert renderer.robot_model.startswith("walking G1")
    drawn = renderer.model.geom_type == mujoco.mjtGeom.mjGEOM_MESH
    assert (drawn.sum() == 59 and renderer.model.nmesh == 35) if meshes else not renderer.model.nmesh
    assert renderer.model.nq - renderer.root == 36
    state, *_ = run(walking, [[1.0, 0.0, 0.0]] * 3)
    first, last = (env.planar_state(env_cfg, jax.tree_util.tree_map(lambda leaf: np.asarray(leaf)[:1], item))
                   for item in (start, state))
    images = [mjx_render.render_frame(env_cfg, last, status="running", subframe=index, previous=first)
              for index in (0, 4)]
    assert images[0].shape == (360, 480, 3) and images[0].dtype == np.uint8
    assert len(np.unique(images[0].reshape(-1, 3), axis=0)) > 500      # a lit 3-D scene, not a flat fill
    assert not np.array_equal(images[0], images[1])                     # the body moves within a control step
