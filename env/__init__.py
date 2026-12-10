"""Common reset/step/observe environment interface."""


# The shared JAX SocialNav task serves two robot steps: the analytic robot model ("jax") and
# MuJoCo MJX ("mjx", env/mjx_env). The environment name selects between them.
MUJOCO_SCENARIO = "mujoco_social_nav"
JAX_TASK_BACKENDS = ("jax", "mjx")


def env_backend(config):
    """How the selected environment advances the robot.

    env=mujoco_social_nav uses MuJoCo MJX; other SocialNav environments use the analytic
    model. An explicit env.backend (the CRAX configuration) takes precedence.
    """
    backend = config.env.get("backend")
    if backend is not None:
        return backend
    return "mjx" if config.env.get("scenario") == MUJOCO_SCENARIO else "jax"


def frame_renderer(env_cfg):
    """Video frame function: the MuJoCo scene for env=mujoco_social_nav, otherwise the 2-D plot."""
    from env.jax_env.jax_render import render_jax_social_nav_frame
    if getattr(env_cfg, "render", None) is None:
        return render_jax_social_nav_frame
    from env.mjx_env import mjx_render
    try:
        mjx_render.prepare(env_cfg)
    except Exception as error:  # No usable OpenGL context is a property of the machine.
        print(f"MuJoCo rendering unavailable ({type(error).__name__}: {error}); "
              "using the 2-D renderer.", flush=True)
        return render_jax_social_nav_frame
    return mjx_render.render_frame


def make_env(config, *, robot=None):
    backend = env_backend(config)
    if backend in JAX_TASK_BACKENDS:
        from env.jax_env.jax_social_nav import JaxSocialNav
        return JaxSocialNav()
    if backend == "crax_mjx":
        from env.crax_env.crax_social_nav import CraxSocialNav
        return CraxSocialNav(config, robot=robot)
    raise ValueError(f"Unsupported environment backend {backend!r}; use jax, mjx or crax_mjx")


def episode_outcomes(done, success, collision, qp_failure=None):
    """Classify ended episodes in priority order: QP failure, collision, goal, timeout."""
    import jax.numpy as jnp

    ended = jnp.asarray(done) > 0.5
    failed = jnp.zeros_like(ended) if qp_failure is None else ended & (jnp.asarray(qp_failure) > 0.5)
    collision = ended & ~failed & (jnp.asarray(collision) > 0.5)
    success = ended & ~failed & ~collision & (jnp.asarray(success) > 0.5)
    timeout = ended & ~(failed | collision | success)
    return success, collision, timeout, failed


def finish_qp_failure(state, proposed, reward, done, metrics, failed, collision_penalty):
    """Discard failed rows' proposed transition; no placeholder action is committed."""
    import jax
    import jax.numpy as jnp

    metrics = dict(metrics)
    failed = (jnp.zeros_like(done, dtype=bool) if failed is None
              else jax.lax.stop_gradient(jnp.asarray(failed, dtype=bool)))
    if failed.shape != done.shape:
        raise ValueError("qp_failure must have one flag per environment")

    def select(old, new):
        if new.ndim == 0:
            return new
        mask = failed.reshape(failed.shape + (1,)*(new.ndim-failed.ndim))
        return jnp.where(mask, old, new)

    next_state = jax.tree_util.tree_map(select, state, proposed)
    terminal_reward = jnp.asarray(collision_penalty / 10., reward.dtype)
    metrics["episode_return"] = jnp.where(
        failed, metrics["episode_return"] - reward + terminal_reward,
        metrics["episode_return"])
    for key in ("success", "collision", "timeout", "truncated",
                "physical_contact", "boundary_violation", "robot_omega_delta", "robot_omega_delta_penalty"):
        if key in metrics:
            metrics[key] = jnp.where(failed, jnp.zeros_like(metrics[key]), metrics[key])
    if "terminated" in metrics:
        metrics["terminated"] = jnp.where(failed, jnp.ones_like(metrics["terminated"]), metrics["terminated"])
    metrics["qp_failure"] = failed.astype(jnp.float32)
    return next_state, jnp.where(failed, terminal_reward, reward), jnp.maximum(done, failed), metrics
