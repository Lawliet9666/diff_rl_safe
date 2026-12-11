"""Videos for env=mujoco_social_nav are drawn by MuJoCo; other environments keep the 2-D plot."""
import jax
import numpy as np
import pytest

from conftest import ROOT, build_env

mujoco = pytest.importorskip("mujoco.mjx", reason="env=mujoco_social_nav needs MuJoCo MJX") and pytest.importorskip("mujoco")

MUJOCO = ("robot=humanoid", "env.humans.num_humans=6", "env=mujoco_social_nav",
          "env.simulation.humanoid_body=reduced")  # The walking G1's videos: test_mjx_walking_g1.py.
G1 = ROOT / "data" / "assets" / "unitree_g1" / "g1.xml"


def scene(*overrides):
    from env.mjx_env.mjx_render import DEFAULTS, build_scene

    env_cfg = build_env(*MUJOCO, *overrides)[3]
    return build_scene(env_cfg, {**DEFAULTS, **env_cfg.render})


def test_scene_compiles_with_a_simple_figure_when_the_g1_model_is_missing():
    model, root, description = scene("env.render.humanoid_model=missing/g1.xml")
    assert description == "simple figure" and model.joint(root).type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert model.nmocap == 6 + 2  # pedestrians, goal and robot footprint


@pytest.mark.skipif(not G1.is_file(), reason="Unitree G1 model not installed under data/assets")
def test_scene_uses_the_g1_model_when_present():
    model, root, description = scene()
    assert description == str(G1) and model.nmesh > 0 and root.startswith("robot/")


X2 = ROOT / "data" / "assets" / "skydio_x2" / "x2.xml"


TIAGO = ROOT / "data" / "assets" / "pal_tiago" / "tiago.xml"


@pytest.mark.skipif(not TIAGO.is_file(), reason="PAL TIAGo model not installed under data/assets")
def test_unicycle_is_drawn_as_tiago_in_its_home_pose():
    from env.mjx_env.mjx_render import SceneRenderer, build_scene, DEFAULTS

    env_cfg = build_env("robot=unicycle", "env.humans.num_humans=6", "env=mujoco_social_nav",
                        "env.render.width=480", "env.render.height=360")[3]
    model, root, description = build_scene(env_cfg, {**DEFAULTS, **env_cfg.render})
    assert description == str(TIAGO) and model.nmesh > 10 and model.nu == 0     # display only
    try:
        renderer = SceneRenderer(env_cfg)
    except Exception as error:  # noqa: BLE001  (no offscreen OpenGL context on this machine)
        pytest.skip(f"no offscreen OpenGL context: {error}")
    try:
        torso = renderer.model.joint("robot/torso_lift_joint").qposadr[0]
        assert renderer.data.qpos[torso] == pytest.approx(0.15)
    finally:
        renderer.close()


@pytest.mark.skipif(not X2.is_file(), reason="Skydio X2 model not installed under data/assets")
def test_quadrotor_is_drawn_as_the_skydio_x2_at_its_centre_of_mass():
    from env.mjx_env.mjx_render import SceneRenderer

    env_cfg = build_env("robot=quadrotor", "env.humans.num_humans=6", "env=mujoco_social_nav",
                        "env.render.width=480", "env.render.height=360")[3]
    try:
        renderer = SceneRenderer(env_cfg)
    except Exception as error:  # noqa: BLE001  (no offscreen OpenGL context on this machine)
        pytest.skip(f"no offscreen OpenGL context: {error}")
    try:
        assert renderer.robot_model == str(X2) and renderer.model.nmesh == 1
        assert renderer.model.nu == 0 and renderer.model.nsensor == 0            # display only
        assert 0. < abs(renderer.center_of_mass[2]) < 0.1                        # rotors sit above the origin
    finally:
        renderer.close()


@pytest.mark.parametrize("robot_type", ["humanoid", "quadrotor"])
def test_analytic_environment_keeps_the_plot_renderer(robot_type):
    from env import frame_renderer, plot_frame

    _, _, env, env_cfg = build_env(f"robot={robot_type}", "env.humans.num_humans=6")
    assert env_cfg.render is None and frame_renderer(env_cfg) == (plot_frame, 1)
    image = plot_frame(env_cfg, env.reset_fn(env_cfg, jax.random.PRNGKey(0), 1), status="running")  # full state
    assert image.ndim == 3 and image.shape[2] == 3


@pytest.mark.parametrize("robot_type, description", [
    ("single_integrator", "round base"), ("double_integrator", "round base"),
    ("unicycle", "wheeled base"), ("quadrotor", "quadrotor frame")])
def test_each_robot_has_its_own_body(robot_type, description):
    from env.mjx_env.mjx_render import DEFAULTS, build_scene

    env_cfg = build_env(f"robot={robot_type}", "env.humans.num_humans=6", "env=mujoco_social_nav",
                        "env.render.quadrotor_model=missing/x2.xml", "env.render.unicycle_model=missing/tiago.xml")[3]
    model, root, found = build_scene(env_cfg, {**DEFAULTS, **env_cfg.render})
    assert found == description and model.joint(root).type[0] == mujoco.mjtJoint.mjJNT_FREE


def test_frame_is_a_rendered_scene_with_banner():
    try:  # Offscreen OpenGL is a property of the machine, not of this code.
        probe = mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>"), 8, 8)
        probe.close()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no offscreen OpenGL context: {error}")
    from env import frame_renderer
    from env.mjx_env import mjx_render

    _, _, env, env_cfg = build_env(*MUJOCO, "env.render.width=480", "env.render.height=360")
    assert frame_renderer(env_cfg) == (mjx_render.render_frame, 1)
    # Callers pass full robot states; the reduced humanoid's is [x, y, yaw, vf, vl].
    state = env.reset_fn(env_cfg, jax.random.PRNGKey(0), 1)
    trajectory = np.asarray(state.robot_state)[0, :2] + np.array([[0., 0.], [.3, .1], [.6, .1]])
    image = mjx_render.render_frame(env_cfg, state, status="running", robot_traj=trajectory,
                                    qp_viz=dict(topk_ids=np.array([0, 1])))
    assert image.shape == (360, 480, 3) and image.dtype == np.uint8
    assert len(np.unique(image.reshape(-1, 3), axis=0)) > 500      # a lit 3-D scene, not a flat fill
    assert np.all(image[2, 5] == (25, 30, 35))                     # status banner
