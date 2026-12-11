"""Advance the reduced robot models with MuJoCo MJX.

The MuJoCo state is rebuilt from the public robot state at every step, so the environment
never carries simulator data: resets, boundary clipping and rejected-step rollbacks only
have to edit ``state.robot_state``. Models are contact-free; the crowd, collision check,
reward and observation stay in the shared task code.
"""
import jax
import jax.numpy as jnp

from env.robots import RobotStep, angle_normalize


def _planar_base_xml(timestep, radius, height):
    """A body that slides in x/y and yaws about z; the reduced model supplies its velocities."""
    return f"""
<mujoco model="planar_base">
  <option timestep="{timestep!r}" gravity="0 0 0" integrator="Euler"/>
  <worldbody>
    <body name="robot" pos="0 0 {height / 2!r}">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/>
      <joint name="yaw" type="hinge" axis="0 0 1"/>
      <geom name="robot" type="cylinder" size="{radius!r} {height / 2!r}" mass="1"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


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


_BUILDERS = {"humanoid": _humanoid}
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
