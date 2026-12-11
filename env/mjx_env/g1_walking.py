"""Walking Unitree G1 for env=mujoco_social_nav: the reduced humanoid on a real body.

The navigation action [af, al, yaw rate] keeps its reduced-model meaning. Its integral, the
body-frame velocity [vf, vl], is sent together with the yaw rate as a velocity command to a
frozen velocity-tracking policy, which moves the 29 joints of a Unitree G1 simulated by
MuJoCo MJX (foot-floor contacts). The task sees the reduced state
[measured x, measured y, measured yaw, commanded vf, commanded vl]; the commanded velocity
saturates at the range the tracker was trained on.

Rates: navigation action every env.dt -> tracker at 50 Hz -> joint PD and physics at 500 Hz.
The model, PD gains and tracker weights come from DODGER (arXiv 2609.38873); see
assets/g1/NOTICE.md. The tracker constants below are part of the trained policy.
"""
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from env.obstacle.obstacle import outer_motion_bounds

ASSETS = Path(__file__).resolve().parent / "assets" / "g1"
MODEL_XML = ASSETS / "g1_mjx_feetonly.xml"
TRACKER_WEIGHTS = ASSETS / "velocity_tracker.npz"

PHYSICS_DT = 0.002   # s; joint PD and contact physics
TRACKER_DT = 0.02    # s; velocity tracker period
GAIT_PERIOD = 0.6    # s; gait clock of the tracker
STAND_HEIGHT = 0.785  # m; pelvis height of the standing pose
FALL_HEIGHT = 0.45   # m; the robot has fallen when its pelvis is lower
# Velocity commands [vf m/s, vl m/s, yaw rate rad/s] the tracker was trained on.
COMMAND_LOW, COMMAND_HIGH = (-1.0, -1.0, -1.0), (2.0, 1.0, 1.0)

# Order of the tracker's joint inputs and outputs; the model's actuators use the same order.
JOINTS = tuple(
    f"{side}_{name}_joint" for side in ("left", "right")
    for name in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
) + ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") + tuple(
    f"{side}_{name}_joint" for side in ("left", "right")
    for name in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                 "wrist_roll", "wrist_pitch", "wrist_yaw"))


def _per_joint(leg, waist, arm):
    """Left leg, right leg, waist, left arm, right arm."""
    return np.array(leg*2 + waist + arm*2)


STIFFNESS = _per_joint((40.2, 99.1, 40.2, 99.1, 28.5, 28.5), (40.2, 28.5, 28.5), (14.3,)*5 + (16.8,)*2)  # N m/rad
DAMPING = _per_joint((2.6, 6.3, 2.6, 6.3, 1.8, 1.8), (2.6, 1.8, 1.8), (.9,)*5 + (1.1,)*2)  # N m s/rad
ACTION_SCALE = _per_joint((.55, .35, .55, .35, .44, .44), (.55, .44, .44), (.44,)*5 + (.07,)*2)  # rad per unit output
DEFAULT_POSE = np.array((-.1, 0., 0., .3, -.2, 0.)*2 + (0., 0., 0.)
                        + (.35, .18, 0., .87, 0., 0., 0.) + (.35, -.18, 0., .87, 0., 0., 0.))


class G1State(NamedTuple):
    """Simulator state carried between control steps (JaxSocialNavState.sim)."""
    qpos: jnp.ndarray         # [36] pelvis position and quaternion, 29 joint angles
    qvel: jnp.ndarray         # [35]
    warmstart: jnp.ndarray    # [35] contact-solver warm start
    last_action: jnp.ndarray  # [29] previous tracker output
    phase_time: jnp.ndarray   # [] gait clock [s]
    frames: jnp.ndarray       # [tracker steps, 36] qpos after each tracker step of the last control step (videos)


def _model_tree(meshes=None):
    """Parse the G1 MJCF. Returns (root element, mesh files by name).

    Mesh geoms are display-only (every body has explicit inertia). With meshes=None they are
    left out, so no mesh files are needed; otherwise the STL files are read from that folder.
    """
    root, files = ElementTree.parse(MODEL_XML).getroot(), {}
    for parent in list(root.iter()):
        for child in list(parent):
            if meshes is None and (child.tag == "mesh" or (child.tag == "geom" and "mesh" in child.attrib)):
                parent.remove(child)
            elif child.tag == "mesh":
                name = Path(child.get("file")).name
                child.set("file", name)
                files[name] = (Path(meshes) / name).read_bytes()
    return root, files


def display_model(meshes=None):
    """MJCF and mesh files of the G1 for videos: the simulated body without contacts and motors.

    Without meshes the links are drawn as capsules between consecutive joints.
    """
    root, files = _model_tree(meshes)
    for name in ("option", "contact", "actuator", "sensor"):
        root.remove(root.find(name))
    if meshes is None:
        for parent in list(root.iter("body")):
            for child in parent.findall("body"):
                offset = [float(value) for value in child.get("pos", "0 0 0").split()]
                if np.linalg.norm(offset) > 1e-3:
                    ElementTree.SubElement(parent, "geom", type="capsule", size="0.035", rgba=".72 .74 .78 1",
                                           fromto="0 0 0 " + " ".join(map(repr, offset)))
        torso = next(body for body in root.iter("body") if body.get("name") == "torso_link")
        ElementTree.SubElement(torso, "geom", type="capsule", size="0.09", rgba=".72 .74 .78 1",
                               fromto="0 0 0.05 0 0 0.28")
        ElementTree.SubElement(torso, "geom", type="sphere", size="0.085", rgba=".2 .2 .2 1", pos="0 0 0.45")
    return ElementTree.tostring(root, encoding="unicode"), files


def load_model():
    """The G1 on a flat floor with the tracker's PD gains (physics; no mesh files needed)."""
    import mujoco

    root, _ = _model_tree()
    ElementTree.SubElement(root.find("worldbody"), "geom", name="floor", type="plane", size="0 0 0.01")
    model = mujoco.MjModel.from_xml_string(ElementTree.tostring(root, encoding="unicode"))
    names = tuple(model.actuator(index).name for index in range(model.nu))
    joints = tuple(model.joint(index).name for index in range(1, model.njnt))
    if names != JOINTS or joints != JOINTS:
        raise ValueError(f"{MODEL_XML.name}: joint or actuator order differs from the velocity tracker")
    model.opt.timestep = PHYSICS_DT
    # The tracker's deployed PD controller; joint damping would otherwise be counted twice.
    model.actuator_gainprm[:, 0] = STIFFNESS
    model.actuator_biasprm[:, 1] = -STIFFNESS
    model.actuator_biasprm[:, 2] = -DAMPING
    model.dof_damping[6:] = 0.0
    return model


def load_tracker(dtype):
    """Frozen velocity tracker: 98 observations -> 29 joint-target offsets (ELU MLP)."""
    with np.load(TRACKER_WEIGHTS) as archive:
        mean, std = (jnp.asarray(archive[name], dtype) for name in ("mean", "std"))
        layers = [(jnp.asarray(archive[f"weight_{index}"], dtype), jnp.asarray(archive[f"bias_{index}"], dtype))
                  for index in range(4)]

    def tracker(observation):
        hidden = (observation - mean) / jnp.maximum(std, 1e-6)
        for weight, bias in layers[:-1]:
            hidden = jax.nn.elu(weight @ hidden + bias)
        weight, bias = layers[-1]
        return weight @ hidden + bias

    return tracker


def rotation_matrix(quat):
    w, x, y, z = quat
    return jnp.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                      [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                      [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])


def make_walking_g1(robot, dt):
    """Return (robot_step, robot_sim) for the walking G1.

    robot_sim(robot_state) -> G1State standing at the reduced state's pose.
    robot_step(cfg, x, u, sim) -> (next reduced state, mean world velocity x/y, applied action,
    command speed limit violated, next G1State, fell). The applied action differs from u only
    where the velocity command saturates.
    """
    from .mjx_physics import import_mjx

    _, mjx = import_mjx()
    tracker_steps, physics_steps = round(dt / TRACKER_DT), round(TRACKER_DT / PHYSICS_DT)
    if tracker_steps < 1 or abs(tracker_steps * TRACKER_DT - dt) > 1e-9:
        raise ValueError(f"the walking G1 needs env.dt to be a multiple of {TRACKER_DT} s, got {dt}")
    mj_model = load_model()
    model, template = mjx.put_model(mj_model), mjx.make_data(mj_model)
    dtype = template.qpos.dtype
    tracker = load_tracker(dtype)
    default, scale = jnp.asarray(DEFAULT_POSE, dtype), jnp.asarray(ACTION_SCALE, dtype)
    low, high = jnp.asarray(COMMAND_LOW, dtype), jnp.asarray(COMMAND_HIGH, dtype)
    down = jnp.asarray([0., 0., -1.], dtype)

    def robot_sim(robot_state):
        yaw = robot_state[2].astype(dtype)
        qpos = jnp.concatenate([
            robot_state[:2].astype(dtype), jnp.asarray([STAND_HEIGHT], dtype),
            jnp.stack([jnp.cos(yaw / 2), jnp.zeros((), dtype), jnp.zeros((), dtype), jnp.sin(yaw / 2)]),
            default])
        return G1State(qpos, jnp.zeros(mj_model.nv, dtype), jnp.zeros(mj_model.nv, dtype),
                       jnp.zeros(mj_model.nu, dtype), jnp.zeros((), dtype),
                       jnp.tile(qpos, (tracker_steps, 1)))

    def physics_step(carry, target):
        qpos, qvel, warmstart = carry
        data = mjx.step(model, template.replace(qpos=qpos, qvel=qvel, qacc_warmstart=warmstart, ctrl=target))
        return (data.qpos, data.qvel, data.qacc_warmstart), None

    def robot_step(cfg, x, u, sim):
        u = jnp.asarray(u, dtype=x.dtype)

        def command_after(time):
            """Velocity command of the reduced model after holding u for `time`, inside the tracker's range."""
            return jnp.clip(jnp.concatenate([x[3:5] + u[:2] * time, u[2:3]]), low, high)

        def tracker_step(carry, index):
            qpos, qvel, warmstart, last_action, phase_time = carry
            command = command_after((index + 1) * TRACKER_DT)
            phase = 2 * jnp.pi * phase_time / GAIT_PERIOD
            gait = jnp.where(jnp.linalg.norm(command) < 0.1, 0.0, jnp.stack([jnp.sin(phase), jnp.cos(phase)]))
            observation = jnp.concatenate([
                qvel[3:6], rotation_matrix(qpos[3:7]).T @ down, command, gait,
                qpos[7:] - default, qvel[6:], last_action])
            action = tracker(observation)
            target = jnp.broadcast_to(default + scale * action, (physics_steps, mj_model.nu))
            (qpos, qvel, warmstart), _ = jax.lax.scan(physics_step, (qpos, qvel, warmstart), target)
            return (qpos, qvel, warmstart, action, phase_time + TRACKER_DT), qpos

        start = (sim.qpos, sim.qvel, sim.warmstart, sim.last_action, sim.phase_time)
        (qpos, qvel, warmstart, last_action, phase_time), frames = jax.lax.scan(
            tracker_step, start, jnp.arange(tracker_steps))
        finite = jnp.all(jnp.isfinite(qpos)) & jnp.all(jnp.isfinite(qvel))
        fell = jnp.any(frames[:, 2] < FALL_HEIGHT) | ~finite
        velocity = (qpos[:2] - sim.qpos[:2]) / cfg.dt
        # Same outer walls as the analytic robot; a shift is exact on a flat floor.
        outer_low, outer_high = outer_motion_bounds(cfg)
        qpos = qpos.at[:2].set(jnp.clip(qpos[:2], outer_low, outer_high))
        rotation = rotation_matrix(qpos[3:7])
        command = command_after(cfg.dt)
        state = jnp.concatenate([qpos[:2], jnp.arctan2(rotation[1, 0], rotation[0, 0])[None],
                                 command[:2]]).astype(x.dtype)
        applied = jnp.concatenate([(command[:2] - x[3:5]) / cfg.dt, command[2:]]).astype(x.dtype)
        moved = G1State(qpos, qvel, warmstart, last_action, phase_time, frames)
        # A diverged simulation ends the episode as a fall and keeps the last finite state.
        state, velocity = jnp.where(finite, state, x), jnp.where(finite, velocity, 0.0)
        moved = jax.tree_util.tree_map(lambda new, old: jnp.where(finite, new, old), moved, sim)
        valid = robot.check_state_limits(state, cfg.state_tolerance)
        return state, velocity.astype(x.dtype), jnp.where(finite, applied, 0.0), ~valid, moved, fell

    return robot_step, robot_sim
