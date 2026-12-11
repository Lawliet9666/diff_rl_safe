"""MuJoCo videos for env=mujoco_social_nav: an offscreen 3-D replay of recorded states.

The scene is a render-only MuJoCo model (checkered floor, pedestrians, goal, robot), posed from
the full robot states the task already records. A walking G1 (env.simulation.humanoid_body=g1)
is drawn as the simulated body with its recorded joint angles, one frame per tracker step. The
reduced humanoid glides in a standing pose. G1 meshes are read from the folder of
``env.render.humanoid_model``; without them the walking G1 is a capsule skeleton and the
reduced humanoid a simple figure. The quadrotor is drawn at its height and attitude as the
Skydio X2 of MuJoCo Menagerie when ``env.render.quadrotor_model`` exists (display only: the
physics stays the reduced model), otherwise as a simple X-frame. The unicycle is drawn as PAL
TIAGo (MuJoCo Menagerie, a differential-drive robot) in its home pose when
``env.render.unicycle_model`` exists, otherwise as a wheeled base with a heading nose. The single
and double integrator are a round mobile base.
"""
import xml.etree.ElementTree as ElementTree
import atexit
import math
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = dict(width=960, height=720, inset=250, distance=9.0, azimuth=135.0, elevation=-32.0,
                humanoid_model="data/assets/unitree_g1/g1.xml",
                quadrotor_model="data/assets/skydio_x2/x2.xml",
                unicycle_model="data/assets/pal_tiago/tiago.xml")
BANNER = 46
PEDESTRIAN_HEIGHT = 1.7
GREY, RED, BLUE, YELLOW = (.62, .64, .68, 1.), (.90, .12, .10, 1.), (.15, .42, .95, 1.), (.96, .80, .12, .85)
# Standing pose of the G1 (joint-name suffix -> angle [rad]); unknown joints stay at zero.
G1_ROOT_HEIGHT = 0.7837
G1_POSE = {"hip_pitch_joint": -0.1, "knee_joint": 0.3, "ankle_pitch_joint": -0.2,
           "shoulder_pitch_joint": 0.2, "elbow_joint": 1.28,
           "left_shoulder_roll_joint": 0.2, "right_shoulder_roll_joint": -0.2}
# TIAGo's home pose (Menagerie tiago_velocity.xml): torso lifted, arm tucked.
TIAGO_POSE = {"torso_lift_joint": 0.15, "arm_1_joint": 0.20, "arm_2_joint": -1.34, "arm_3_joint": -0.20,
              "arm_4_joint": 1.94, "arm_5_joint": -1.57, "arm_6_joint": 1.37, "arm_7_joint": 0.0}


def _scene_xml(cfg, settings):
    low, high = np.asarray(cfg.workspace_low, float), np.asarray(cfg.workspace_high, float)
    center, half = ((low + high) / 2).tolist(), ((high - low) / 2).tolist()
    low, high = low.tolist(), high.tolist()  # Plain floats: numpy scalars do not format as XML numbers.
    radius, tolerance = float(cfg.human_radius), float(cfg.goal_tolerance)
    cylinder = PEDESTRIAN_HEIGHT / 2 - radius
    edges = "".join(
        f'<geom type="box" pos="{x!r} {y!r} .01" size="{sx!r} {sy!r} .01" rgba=".95 .95 .95 1"/>'
        for x, y, sx, sy in ((center[0], low[1], half[0], .03), (center[0], high[1], half[0], .03),
                             (low[0], center[1], .03, half[1]), (high[0], center[1], .03, half[1])))
    humans = "".join(
        f'<body name="human{i}" mocap="true" pos="{100 + 2 * i} 100 0">'
        f'<geom name="human{i}" type="capsule" fromto="0 0 {radius!r} 0 0 {radius + 2 * cylinder!r}" '
        f'size="{radius!r}" rgba="{" ".join(map(str, GREY))}"/></body>'
        for i in range(int(cfg.num_humans)))
    return f"""
<mujoco model="social_nav_scene">
  <visual>
    <global offwidth="{settings['width']}" offheight="{settings['height']}"/>
    <headlight diffuse=".6 .6 .6" ambient=".35 .35 .35" specular="0 0 0"/>
    <rgba haze=".15 .25 .35 1"/>
    <quality shadowsize="4096"/>
  </visual>
  <statistic extent="12" center="{center[0]!r} {center[1]!r} 1"/>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".32 .46 .62" rgb2=".02 .03 .05"
             width="512" height="3072"/>
    <texture name="ground" type="2d" builtin="checker" mark="edge" rgb1=".2 .3 .4" rgb2=".1 .2 .3"
             markrgb=".8 .8 .8" width="300" height="300"/>
    <material name="ground" texture="ground" texuniform="true" texrepeat="1 1" reflectance=".2"/>
  </asset>
  <worldbody>
    <light name="sun" pos="0 0 8" dir="-.35 -.25 -1" directional="true" castshadow="true"
           diffuse=".75 .75 .75" specular=".1 .1 .1"/>
    <geom name="floor" type="plane" size="0 0 .05" material="ground"/>
    {edges}
    <body name="goal" mocap="true" pos="0 0 .012">
      <geom name="goal" type="cylinder" size="{tolerance!r} .012" rgba="{" ".join(map(str, YELLOW))}"/>
    </body>
    <body name="footprint" mocap="true" pos="0 0 .008">
      <geom name="footprint" type="cylinder" size="{float(cfg.robot_radius)!r} .008" rgba=".15 .42 .95 .45"/>
    </body>
    {humans}
  </worldbody>
</mujoco>
"""


def _simple_figure(spec, mujoco):
    """Fallback humanoid: torso, head and legs on a free-floating root at G1 pelvis height."""
    body = spec.worldbody.add_body(name="figure", pos=[0, 0, G1_ROOT_HEIGHT])
    body.add_freejoint(name="figure_root")
    capsule, sphere = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE
    body.add_geom(type=capsule, fromto=[0, 0, .05, 0, 0, .42], size=[.13, 0, 0], rgba=BLUE)
    body.add_geom(type=sphere, pos=[0, 0, .62], size=[.11, 0, 0], rgba=(.85, .88, .95, 1.))
    body.add_geom(type=sphere, pos=[.1, 0, .63], size=[.035, 0, 0], rgba=(.1, .1, .1, 1.))
    for side in (-1, 1):
        body.add_geom(type=capsule, fromto=[0, side * .09, -.02, 0, side * .09, -.72],
                      size=[.065, 0, 0], rgba=(.2, .22, .3, 1.))
        body.add_geom(type=capsule, fromto=[0, side * .2, .36, .05, side * .22, .02],
                      size=[.045, 0, 0], rgba=BLUE)
    return "figure_root"


def _walking_g1(mujoco, model_path):
    """The simulated G1 as a display model. Returns (spec, description)."""
    from env.mjx_env import g1_walking

    if model_path is not None and model_path.is_file():
        meshes = model_path.parent / mujoco.MjSpec.from_file(str(model_path)).meshdir
        try:
            xml, files = g1_walking.display_model(meshes)
            return mujoco.MjSpec.from_string(xml, assets=files), f"walking G1, meshes from {meshes}"
        except OSError:
            pass  # Meshes incomplete: draw the skeleton.
    xml, files = g1_walking.display_model()
    return mujoco.MjSpec.from_string(xml, assets=files), "walking G1, capsule skeleton"


def _mobile_base(spec, mujoco, wheels):
    """Round base on the floor (origin at floor height); a nose and wheels mark the heading."""
    body = spec.worldbody.add_body(name="figure", pos=[0, 0, 0])
    body.add_freejoint(name="figure_root")
    cylinder, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    body.add_geom(type=cylinder, pos=[0, 0, .14], size=[.26, .1, 0], rgba=BLUE)
    body.add_geom(type=cylinder, pos=[0, 0, .26], size=[.2, .02, 0], rgba=(.85, .88, .95, 1.))
    if wheels:
        body.add_geom(type=box, pos=[.25, 0, .2], size=[.08, .04, .04], rgba=(.96, .80, .12, 1.))
        for side in (-1, 1):
            body.add_geom(type=cylinder, pos=[0, side * .27, .09], size=[.09, .025, 0],
                          quat=[math.sqrt(.5), math.sqrt(.5), 0, 0], rgba=(.12, .12, .14, 1.))
    return "figure_root"


def _quadrotor_frame(spec, mujoco):
    """X-frame quadrotor (origin at its centre of mass); the front rotors are yellow."""
    body = spec.worldbody.add_body(name="figure", pos=[0, 0, 1])
    body.add_freejoint(name="figure_root")
    capsule, cylinder, box = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    body.add_geom(type=box, size=[.08, .08, .035], rgba=BLUE)
    for angle in (45, 135, 225, 315):
        x, y = .2 * math.cos(math.radians(angle)), .2 * math.sin(math.radians(angle))
        body.add_geom(type=capsule, fromto=[0, 0, 0, x, y, 0], size=[.015, 0, 0], rgba=(.2, .22, .3, 1.))
        front = x > 0
        body.add_geom(type=cylinder, pos=[x, y, .03], size=[.1, .006, 0],
                      rgba=(.96, .80, .12, .8) if front else (.85, .88, .95, .8))
    return "figure_root"


def _setting_path(settings, name):
    """A model path from the render settings (repo-relative or absolute), or None."""
    path = settings.get(name)
    path = None if not path else Path(str(path))
    return REPO_ROOT / path if path is not None and not path.is_absolute() else path


def _display_only(mujoco, model_path):
    """An MJCF file as a display model: no options, motors, sensors or keyframes; files from its asset folders."""
    root = ElementTree.parse(model_path).getroot()
    for name in ("option", "actuator", "sensor", "keyframe"):
        for element in root.findall(name):
            root.remove(element)
    compiler = root.find("compiler")
    folders = {}
    if compiler is not None:
        asset_dir = compiler.attrib.pop("assetdir", "")
        folders = {tag: model_path.parent / compiler.attrib.pop(f"{tag}dir", asset_dir) for tag in ("mesh", "texture")}
    files = {}
    for element in root.iter():
        if element.tag in ("mesh", "texture") and "file" in element.attrib:
            name = element.get("file")
            files[name] = (folders.get(element.tag, model_path.parent) / name).read_bytes()
    for joint in root.iter("freejoint"):
        joint.set("name", joint.get("name") or "root")
    return mujoco.MjSpec.from_string(ElementTree.tostring(root, encoding="unicode"), assets=files)


def build_scene(cfg, settings):
    """Compile the render-only model. Returns (model, root joint name, robot model description)."""
    import mujoco

    spec = mujoco.MjSpec.from_string(_scene_xml(cfg, settings))
    model_path = _setting_path(settings, "humanoid_model")
    display_path = _setting_path(settings, {"quadrotor": "quadrotor_model", "unicycle": "unicycle_model"}.get(
        cfg.robot_type, ""))
    if display_path is not None and display_path.is_file():  # Skydio X2 (quadrotor), TIAGo (unicycle)
        robot = _display_only(mujoco, display_path)
        root = next(joint.name for joint in robot.joints if joint.type == mujoco.mjtJoint.mjJNT_FREE)
        spec.attach(robot, frame=spec.worldbody.add_frame(), prefix="robot/")
        return spec.compile(), f"robot/{root}", str(display_path)
    if cfg.robot_sim is not None:
        robot, description = _walking_g1(mujoco, model_path)
        root = next(joint.name for joint in robot.joints
                    if joint.type == mujoco.mjtJoint.mjJNT_FREE)
        spec.attach(robot, frame=spec.worldbody.add_frame(), prefix="robot/")
        return spec.compile(), f"robot/{root}", description
    if cfg.robot_type == "humanoid" and model_path is not None and model_path.is_file():
        robot = mujoco.MjSpec.from_file(str(model_path))
        root = next(joint.name for joint in robot.joints
                    if joint.type == mujoco.mjtJoint.mjJNT_FREE)
        spec.attach(robot, frame=spec.worldbody.add_frame(), prefix="robot/")
        return spec.compile(), f"robot/{root}", str(model_path)
    # Add the robot body before compiling.
    if cfg.robot_type == "humanoid":
        root, description = _simple_figure(spec, mujoco), "simple figure"
    elif cfg.robot_type == "quadrotor":
        root, description = _quadrotor_frame(spec, mujoco), "quadrotor frame"
    else:
        wheels = cfg.robot_type == "unicycle"
        root, description = _mobile_base(spec, mujoco, wheels), "wheeled base" if wheels else "round base"
    return spec.compile(), root, description


class SceneRenderer:
    """Poses the render-only scene and returns RGB frames with a status banner."""

    def __init__(self, cfg):
        import mujoco

        self.mujoco, self.cfg = mujoco, cfg
        settings = {**DEFAULTS, **(cfg.render or {})}
        self.settings = settings
        self.model, self.root_joint, self.robot_model = build_scene(cfg, settings)
        self.data = mujoco.MjData(self.model)
        self.root = int(self.model.joint(self.root_joint).qposadr[0])
        # Centre of mass in the root body's frame: recorded positions are centres of mass.
        self.center_of_mass = self.model.body_ipos[self.model.jnt_bodyid[self.model.joint(self.root_joint).id]].copy()
        for index in range(self.model.njnt):
            name = self.model.joint(index).name
            for suffix, angle in {**G1_POSE, **TIAGO_POSE}.items():
                if name.startswith("robot/") and name.endswith(suffix):
                    self.data.qpos[self.model.joint(index).qposadr[0]] = angle
        count = int(cfg.num_humans)
        self.human_geoms = np.array([self.model.geom(f"human{i}").id for i in range(count)])
        self.human_mocap = np.array([self.model.body(f"human{i}").mocapid[0] for i in range(count)])
        self.goal_mocap = int(self.model.body("goal").mocapid[0])
        self.footprint_mocap = int(self.model.body("footprint").mocapid[0])
        self.main = mujoco.Renderer(self.model, settings["height"], settings["width"])
        self.overview = mujoco.Renderer(self.model, settings["inset"], settings["inset"])
        self.camera, self.top = mujoco.MjvCamera(), mujoco.MjvCamera()
        self.camera.distance = settings["distance"]
        self.camera.azimuth, self.camera.elevation = settings["azimuth"], settings["elevation"]
        low, high = np.asarray(cfg.workspace_low, float), np.asarray(cfg.workspace_high, float)
        self.top.lookat[:] = [*((low + high) / 2), 0.]
        self.top.azimuth, self.top.elevation = 90., -90.
        # Fit the workspace plus a margin in the square inset (fovy is 45 degrees by default).
        fovy = math.radians(float(self.model.vis.global_.fovy))
        self.top.distance = 0.5 * 1.25 * float(np.max(high - low)) / math.tan(fovy / 2)
        self.font = _font(17)

    def frame(self, pose, humans, mask, goal, selected, trajectory, lines, body=None):
        """pose: planar [x, y, yaw]. body: robot configuration [position, quaternion, joints...] if
        the robot is not upright on the floor (walking G1, quadrotor)."""
        mujoco, model, data = self.mujoco, self.model, self.data
        x, y, yaw = (float(value) for value in pose)
        if body is None:
            height = G1_ROOT_HEIGHT if self.cfg.robot_type == "humanoid" else 0.
            data.qpos[self.root:self.root + 3] = [x, y, height]
            data.qpos[self.root + 3:self.root + 7] = [math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]
        else:
            data.qpos[self.root:self.root + len(body)] = body
            x, y = float(body[0]), float(body[1])
        active = np.asarray(mask) > .5
        hidden = np.stack([100. + 2 * np.arange(len(active)), np.full(len(active), 100.)], axis=-1)
        data.mocap_pos[self.human_mocap, :2] = np.where(active[:, None], np.asarray(humans), hidden)
        data.mocap_pos[self.goal_mocap, :2] = np.asarray(goal)
        data.mocap_pos[self.footprint_mocap, :2] = [x, y]
        model.geom_rgba[self.human_geoms] = GREY
        for index in np.asarray(selected, int).reshape(-1):
            if 0 <= index < len(active) and active[index]:
                model.geom_rgba[self.human_geoms[index]] = RED
        mujoco.mj_forward(model, data)
        self.camera.lookat[:] = [x, y, 0.9]
        path = np.asarray(trajectory, float).reshape(-1, 2)
        images = []
        for renderer, camera, width in ((self.main, self.camera, .025), (self.overview, self.top, .07)):
            renderer.update_scene(data, camera=camera)
            _add_path(mujoco, renderer.scene, path, width)
            images.append(renderer.render())
        return _compose(images[0], images[1], lines, self.font)

    def close(self):
        self.main.close()
        self.overview.close()


def _add_path(mujoco, scene, path, width):
    """Draw the travelled path just above the floor as connected segments."""
    for start, end in zip(path[:-1], path[1:]):
        if scene.ngeom >= scene.maxgeom or np.allclose(start, end):
            continue
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), np.asarray(BLUE, np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                             np.array([*start, .03]), np.array([*end, .03]))
        scene.ngeom += 1


def _font(size):
    from PIL import ImageFont
    try:
        import matplotlib
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size)
    except (ImportError, OSError):
        return ImageFont.load_default()


def _compose(main, overview, lines, font):
    """Paste the top-down overview into the corner and write the status banner."""
    from PIL import Image, ImageDraw

    image = Image.fromarray(main)
    draw = ImageDraw.Draw(image)
    width = image.size[0]
    draw.rectangle((0, 0, width, BANNER), fill=(25, 30, 35))
    for row, text in enumerate(lines[:2]):
        draw.text((10, 4 + 20 * row), text, fill="white", font=font)
    inset = Image.fromarray(overview)
    left, top = width - inset.size[0] - 10, BANNER + 10
    draw.rectangle((left - 2, top - 2, left + inset.size[0] + 1, top + inset.size[1] + 1), outline="white", width=2)
    image.paste(inset, (left, top))
    return np.asarray(image)


_CACHE = {}


def _close():
    renderer = _CACHE.pop("renderer", None)
    _CACHE.clear()
    if renderer is not None:
        renderer.close()


def _renderer(cfg):
    """One live renderer, rebuilt when the environment changes."""
    if _CACHE.get("cfg") is not cfg:
        first = not _CACHE
        _close()
        _CACHE.update(cfg=cfg, renderer=SceneRenderer(cfg))
        if first:
            # Registered after MuJoCo's own OpenGL teardown, so it runs before it at exit.
            atexit.register(_close)
    return _CACHE["renderer"]


def prepare(env_cfg):
    """Build the scene and its OpenGL context; raises if MuJoCo cannot render here."""
    _renderer(env_cfg)


def mujoco_module():
    import mujoco
    return mujoco


def frames_per_step(env_cfg):
    """Video frames per control step: one per tracker step for a walking body, otherwise 1."""
    if env_cfg.robot_sim is None:
        return 1
    from env.mjx_env.g1_walking import TRACKER_DT
    return round(float(env_cfg.dt) / TRACKER_DT)


def render_frame(env_cfg, state, status="", size=None, robot_traj=None, qp_viz=None, *, robot_type=None,
                 subframe=None, previous=None):
    """One recorded state (full robot state) -> one RGB frame; same arguments as the 2-D renderer.

    For a walking body, subframe=k draws tracker step k of the control step that led to
    `state`, with the pedestrians interpolated from the `previous` recorded state.
    """
    del size
    robot_state = np.asarray(state.robot_state)[0]
    pose = np.asarray(env_cfg.robot.planar_pose(robot_state))
    step = float(np.asarray(state.step_count).reshape(-1)[0])
    humans = np.asarray(state.human_positions)[0]
    trajectory = pose[None, :2] if robot_traj is None else np.asarray(robot_traj)
    label, body = robot_type or env_cfg.robot_type, None
    renderer = _renderer(env_cfg)
    if env_cfg.robot_type == "quadrotor":  # [p(3), v(3), R(9), thrust]: drawn at its height and attitude
        rotation = np.asarray(robot_state[6:15], np.float64)
        quat = np.zeros(4)
        mujoco_module().mju_mat2Quat(quat, rotation)
        origin = np.asarray(robot_state[:3], np.float64) - rotation.reshape(3, 3) @ renderer.center_of_mass
        body = np.concatenate([origin, quat])
    if env_cfg.robot_sim is not None:
        label, body = f"{label} (walking G1)", np.asarray(state.sim.qpos)[0]
        if subframe is not None:
            frames = np.asarray(state.sim.frames)[0]
            body, fraction = frames[subframe], (subframe + 1) / len(frames)
            start = np.asarray(previous.human_positions)[0]
            humans, step = start + fraction * (humans - start), step - 1 + fraction
            trajectory = np.concatenate([trajectory[:-1], body[None, :2]])
            status = status if fraction == 1 else "running"  # The outcome belongs to the end of the step.
    selected = () if qp_viz is None else np.asarray(qp_viz.get("topk_ids", ()))
    lines = [f"MuJoCo MJX | {label} | t = {step * float(env_cfg.dt):.2f} s | {status or 'running'}",
             "red: pedestrians in the safety QP | blue: robot footprint and path | yellow: goal"]
    return renderer.frame(pose, humans, np.asarray(state.human_mask)[0],
                          np.asarray(state.goal_pos)[0], selected, trajectory, lines, body)
