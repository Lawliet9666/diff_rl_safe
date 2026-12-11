"""Advance the reduced robot models with MuJoCo MJX.

The MuJoCo state is rebuilt from the public robot state at every step, so the environment
never carries simulator data: resets, boundary clipping and rejected-step rollbacks only
have to edit ``state.robot_state``. Models are contact-free; the crowd, collision check,
reward and observation stay in the shared task code.

Each robot is set up so that MuJoCo reproduces the analytic step for the same timestep:
velocity-input robots (single integrator, unicycle, humanoid) are moved by writing their
velocity and letting MuJoCo integrate the pose; the double integrator and the quadrotor are
bodies with mass driven by forces (and gravity), integrated with RK4, which is exact for the
force held over a substep.
"""
import jax
import jax.numpy as jnp

from env.robots import RobotStep, angle_normalize


def _planar_base_xml(timestep, radius, height, *, integrator="Euler", motors=False):
    """A unit-mass body that slides in x/y and yaws about z (optionally with x/y force motors)."""
    actuators = ('<actuator><motor name="fx" joint="x" gear="1"/><motor name="fy" joint="y" gear="1"/>'
                 '</actuator>') if motors else ""
    return f"""
<mujoco model="planar_base">
  <option timestep="{timestep!r}" gravity="0 0 0" integrator="{integrator}"/>
  <worldbody>
    <body name="robot" pos="0 0 {height / 2!r}">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/>
      <joint name="yaw" type="hinge" axis="0 0 1"/>
      <geom name="robot" type="cylinder" size="{radius!r} {height / 2!r}" mass="1"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  {actuators}
</mujoco>
"""


def quat_to_mat(quat):
    """Rotation matrix of a unit quaternion [w, x, y, z]."""
    w, x, y, z = quat
    return jnp.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                      [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                      [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])


def mat_to_quat(R):
    """Unit quaternion [w, x, y, z] of a rotation matrix (Shepperd's method, stable for all angles)."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    candidates = jnp.stack([
        jnp.array([1 + trace, R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]),
        jnp.array([R[2, 1] - R[1, 2], 1 + R[0, 0] - R[1, 1] - R[2, 2], R[0, 1] + R[1, 0], R[0, 2] + R[2, 0]]),
        jnp.array([R[0, 2] - R[2, 0], R[0, 1] + R[1, 0], 1 - R[0, 0] + R[1, 1] - R[2, 2], R[1, 2] + R[2, 1]]),
        jnp.array([R[1, 0] - R[0, 1], R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], 1 - R[0, 0] - R[1, 1] + R[2, 2]])])
    # Each row is 4 q_k q (k = w, x, y, z); use the one with the largest |q_k|.
    best = candidates[jnp.argmax(jnp.array([trace, R[0, 0], R[1, 1], R[2, 2]]))]
    return best / jnp.linalg.norm(best)


def _compile(mujoco, mjx, xml):
    model = mjx.put_model(mujoco.MjModel.from_xml_string(xml))
    return model, mjx.make_data(model)


def _single_integrator(robot, timestep, mujoco, mjx):
    """State [x, y, 0], input world velocity [vx, vy] saturated at v_max by the robot."""
    model, template = _compile(mujoco, mjx, _planar_base_xml(timestep, float(robot.radius), 0.4))

    def step_once(x, u):
        applied = robot.step(x, u, timestep).action  # The robot's input saturation.
        qvel = jnp.concatenate([applied, jnp.zeros(1, applied.dtype)]).astype(template.qvel.dtype)
        data = mjx.step(model, template.replace(qpos=template.qpos.at[:2].set(x[:2]), qvel=qvel))
        state = jnp.concatenate([data.qpos[:2].astype(x.dtype), jnp.zeros_like(x[2:3])])
        return RobotStep(state, applied, applied)

    return step_once


def _unicycle(robot, timestep, mujoco, mjx):
    """State [x, y, yaw], input [forward speed, yaw rate] clipped by the robot."""
    model, template = _compile(mujoco, mjx, _planar_base_xml(timestep, float(robot.radius), 0.4))

    def step_once(x, u):
        applied = robot.step(x, u, timestep).action
        v, omega = applied[0], applied[1]
        qvel = jnp.stack([v * jnp.cos(x[2]), v * jnp.sin(x[2]), omega]).astype(template.qvel.dtype)
        data = mjx.step(model, template.replace(qpos=x.astype(template.qpos.dtype), qvel=qvel))
        state = jnp.concatenate([data.qpos[:2], angle_normalize(data.qpos[2:3])]).astype(x.dtype)
        velocity = jnp.stack([v * jnp.cos(state[2]), v * jnp.sin(state[2])])
        return RobotStep(state, velocity, applied)

    return step_once


def _double_integrator(robot, timestep, mujoco, mjx):
    """State [x, y, vx, vy], input world acceleration: a unit mass pushed by x/y force motors."""
    model, template = _compile(mujoco, mjx, _planar_base_xml(
        timestep, float(robot.radius), 0.4, integrator="RK4", motors=True))

    def step_once(x, u):
        data = template.replace(qpos=template.qpos.at[:2].set(x[:2]),
                                qvel=template.qvel.at[:2].set(x[2:]),
                                ctrl=u.astype(template.ctrl.dtype))  # force = mass * acceleration
        data = mjx.step(model, data)
        state = jnp.concatenate([data.qpos[:2], data.qvel[:2]]).astype(x.dtype)
        return RobotStep(state, state[2:], u)

    return step_once


def _quadrotor(robot, timestep, mujoco, mjx):
    """State [p(3), v(3), R(9), thrust], input [body rates(3), thrust rate].

    A free body with the robot's mass under gravity. The body rates are its angular velocity
    (rate-controlled attitude) and the thrust acts along the body z axis. The force is held
    over the substep at its midpoint value, as in the analytic model; RK4 integrates it exactly.
    """
    from env.robots.quadrotor import _rotation_increment

    mass, gravity = float(robot.mass), float(robot.gravity)
    # Equal principal inertias: a body spinning at a held rate keeps it (no gyroscopic torque).
    model, template = _compile(mujoco, mjx, f"""
<mujoco model="quadrotor">
  <option timestep="{timestep!r}" gravity="0 0 {-gravity!r}" integrator="RK4"/>
  <worldbody>
    <body name="robot">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{mass!r}" diaginertia="0.01 0.01 0.01"/>
      <geom name="robot" type="cylinder" size="{float(robot.radius)!r} 0.05" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
""")

    def step_once(x, u):
        p, v, R, thrust = x[:3], x[3:6], x[6:15].reshape(3, 3), x[15]
        R_mid = R @ _rotation_increment(u[:3], timestep / 2)
        force = (thrust + u[3] * timestep / 2) * R_mid[:, 2]
        data = template.replace(qpos=jnp.concatenate([p, mat_to_quat(R)]), qvel=jnp.concatenate([v, u[:3]]),
                                xfrc_applied=template.xfrc_applied.at[1, :3].set(force))
        data = mjx.step(model, data)
        state = jnp.concatenate([data.qpos[:3], data.qvel[:3], quat_to_mat(data.qpos[3:7]).reshape(-1),
                                 (thrust + u[3] * timestep)[None]]).astype(x.dtype)
        return RobotStep(state, state[3:6], u)

    return step_once


def _humanoid(robot, timestep, mujoco, mjx):
    """Reduced humanoid [x, y, yaw, vf, vl] with input [af, al, yaw rate].

    Body-frame velocities turn with the body, so they are integrated here and written to
    MuJoCo as the planar velocity at the substep midpoint; MuJoCo integrates the pose.
    This reproduces HumanoidRobot.step for the same timestep.
    """
    model = mjx.put_model(mujoco.MjModel.from_xml_string(
        _planar_base_xml(timestep, float(robot.radius), 1.3)))
    template = mjx.make_data(model)

    def step_once(x, u):
        midpoint = x.at[2].add(u[2]*timestep/2).at[3:5].add(u[:2]*timestep/2)
        qvel = jnp.concatenate([robot.world_velocity(midpoint), u[2:3]])
        data = mjx.step(model, template.replace(qpos=x[:3], qvel=qvel))
        state = jnp.concatenate([data.qpos[:2], angle_normalize(data.qpos[2:3]),
                                 x[3:5] + u[:2]*timestep])
        return RobotStep(state, robot.world_velocity(state), u)

    return step_once


_BUILDERS = {"single_integrator": _single_integrator, "unicycle": _unicycle,
             "double_integrator": _double_integrator, "humanoid": _humanoid, "quadrotor": _quadrotor}
SUPPORTED_ROBOTS = tuple(_BUILDERS)


def import_mjx():
    """Return (mujoco, mjx) for env=mujoco_social_nav, with the task's 64-bit requirement checked."""
    if not jax.config.x64_enabled:
        raise ValueError("env=mujoco_social_nav requires JAX_ENABLE_X64=true")
    try:
        import mujoco
        from mujoco import mjx
    except ImportError as error:
        raise ImportError(
            "env=mujoco_social_nav needs MuJoCo MJX: pip install mujoco mujoco-mjx") from error
    return mujoco, mjx


def make_mjx_robot_step(robot, timestep, substeps):
    """Return robot_step(cfg, x, u) with the contract of analytic_robot_step."""
    if robot.robot_type not in _BUILDERS:
        raise ValueError(
            f"robot.type={robot.robot_type!r} is not available with env=mujoco_social_nav yet; "
            f"supported: {', '.join(SUPPORTED_ROBOTS)}")
    mujoco, mjx = import_mjx()
    step_once = _BUILDERS[robot.robot_type](robot, float(timestep), mujoco, mjx)

    def robot_step(cfg, x, u):
        u = jnp.asarray(u, dtype=x.dtype)

        def substep(x, _):
            result = step_once(x, u)
            valid = robot.check_state_limits(result.state, cfg.state_tolerance)
            return result.state, (result.velocity[:2], result.action, valid)

        x, (velocity, applied, valid) = jax.lax.scan(substep, x, None, length=int(substeps))
        return x, velocity[-1], applied[-1], ~jnp.all(valid)

    return robot_step
