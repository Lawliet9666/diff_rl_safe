"""Evaluate RL checkpoints or CBF-QP controllers, optionally saving videos."""

from pathlib import Path
from dataclasses import asdict
import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

def _frame_to_rgb_array(frame):
    if hasattr(frame, "convert"):
        return np.asarray(frame.convert("RGB"), dtype=np.uint8)
    array = np.asarray(frame)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    elif array.shape[-1] == 4:
        array = array[:, :, :3]
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


def save_video(path, frames, fps=30):
    import imageio_ffmpeg

    first = _frame_to_rgb_array(frames[0])
    height, width = first.shape[:2]
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-pix_fmt", "yuv420p", str(path)]
    # Avoid forking a running JAX process.
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, close_fds=False) as encoder:
        try:
            for frame in frames:
                rgb = _frame_to_rgb_array(frame)
                if rgb.shape != first.shape:
                    raise ValueError("Video frames must have identical dimensions")
                encoder.stdin.write(rgb.tobytes())
            encoder.stdin.close()
            error = encoder.stderr.read().decode("utf-8", errors="replace")
            if encoder.wait():
                raise RuntimeError(f"FFmpeg video encoding failed: {error}")
        except BaseException:
            encoder.kill()
            encoder.wait()
            raise


def _prepare_controller(config):
    """Prepare controller, environment and reusable JIT functions."""
    from controller import make_controller

    if not isinstance(config.seed, int) or isinstance(config.seed, bool):
        raise ValueError("seed must be an integer")
    from env import JAX_TASK_BACKENDS, env_backend
    if env_backend(config) not in JAX_TASK_BACKENDS:
        raise ValueError("controller runner requires the JAX SocialNav task (analytic or MuJoCo MJX)")
    if config.env.humans.use_gmm:
        raise ValueError("controller runner requires GMM noise disabled")
    if not math.isfinite(config.env.dt) or config.env.dt <= 0:
        raise ValueError("env.dt must be positive")
    if (not isinstance(config.env.max_steps, int) or isinstance(config.env.max_steps, bool)
            or config.env.max_steps <= 0):
        raise ValueError("env.max_steps must be a positive integer")
    if config.robot.type in {"quadrotor", "humanoid"}:
        max_dt = config.robot.max_integration_dt
        if not math.isfinite(max_dt) or max_dt <= 0:
            raise ValueError("robot.max_integration_dt must be positive")
    if "simulation" in config:
        raise ValueError("simulation overrides are no longer supported; configure env.* instead")
    if config.env.humans.num_humans < 1:
        raise ValueError("env.humans.num_humans must be >=1")
    workspace = tuple(float(v) for v in [*config.env.workspace.x, *config.env.workspace.y])
    if (len(workspace) != 4 or not all(math.isfinite(v) for v in workspace)
            or workspace[0] >= workspace[1] or workspace[2] >= workspace[3]):
        raise ValueError("env.workspace requires finite increasing x/y bounds")
    import jax
    from env import make_env

    robot, solver, controller = make_controller(config)
    env = make_env(config, robot=robot)
    cfg = env.config_from_omegaconf(config, robot=robot)._replace(
        state_tolerance=solver.feasibility_tolerance)
    return dict(robot=robot, solver=solver, controller=controller, env=env, cfg=cfg,
                step_fn=jax.jit(lambda state, action, key: env.step_fn(cfg, state, action, key)),
                nominal_fn=jax.jit(type(robot).nominal_control, static_argnames=("self",)),
                warmed=False)


def _controller_failure_diagnostics(state, nominal, obs, result):
    if result.solver_status != "primal infeasible":
        raise RuntimeError(f"unexpected invalid QP result: {result.solver_status}")
    def values(x):
        return [float(v) if np.isfinite(v) else None for v in np.asarray(x).reshape(-1)]
    diagnostic = dict(solver="osqp", solver_status=result.solver_status,
        iterations=result.iterations, state=values(state), nominal=values(nominal),
        candidate=values(result.candidate), kkt_residual=values(result.kkt_residual),
        residual=values(result.residual), centers=values(obs.centers),
        velocities=values(obs.velocities), radii=values(obs.radii), mask=values(obs.mask))
    return "infeasible", "OSQP reports incompatible hard constraints", diagnostic


def _run_controller_episode(config, *, setup=None):
    """Reset and run one controller episode using the prepared setup."""
    import jax
    import jax.numpy as jnp
    from controller.cbf_qp import control_residual, warmup_controller
    from controller import Obstacles

    setup = _prepare_controller(config) if setup is None else setup
    robot_model, solver, controller = setup["robot"], setup["solver"], setup["controller"]
    robot, scenario, seed = str(config.robot.type), str(config.env.scenario), int(config.seed)
    use_slack = config.controller.slack_weight > 0
    env, cfg = setup["env"], setup["cfg"]
    navigation_state = env.reset_fn(cfg, jax.random.PRNGKey(seed), 1)
    crowd = navigation_state
    state = crowd.robot_state[0].astype(jnp.float64)
    goal = crowd.goal_pos[0].astype(jnp.float64)
    advance_env, nominal_control = setup["step_fn"], setup["nominal_fn"]

    def observe_state(current):
        x = current.robot_state[0].astype(jnp.float64)
        obstacles = Obstacles(current.human_positions[0].astype(jnp.float64),
            current.human_vels[0].astype(jnp.float64),
            current.human_radii[0].astype(jnp.float64), current.human_mask[0])
        return x, current.goal_pos[0].astype(jnp.float64), obstacles

    def action_fn(observation):
        x, target, obstacles = observation
        nominal = nominal_control(robot_model, x, target)
        return controller(x, nominal, obstacles)

    if not setup["warmed"]:
        x, target, obstacles = observe_state(navigation_state)
        nominal = nominal_control(robot_model, x, target)
        nominal.block_until_ready()
        warmup_controller(robot_model, x, nominal, obstacles, cfg.dt,
                          qp_obs_top_k=config.controller.qp_obs_top_k)
        # Compile without stepping or consuming RNG.
        advance_env.lower(navigation_state, jnp.zeros((1, robot_model.control_dim), dtype=state.dtype),
                          jax.random.PRNGKey(seed)).compile()
        setup["warmed"] = True
    history = {k: [] for k in ["time", "state", "centers", "status", "active_obstacles",
        "nominal", "action", "requested_action", "min_residual", "initial_safe", "kkt_residual", "solve_ms",
        "qp_valid", "fallback", "solver_status", "slack", "cbf_satisfied",
        "min_cbf_residual", "min_relaxed_cbf_residual", "min_input_residual"]}
    status, reason = "timeout", "environment step limit"
    worst_clearance, min_residual = float("inf"), float("inf")
    violations, failures, path_length = 0, 0, 0.
    infeasible_steps, fallback_steps = 0, 0
    previous_action = jnp.zeros(robot_model.control_dim, dtype=state.dtype)
    failure = None
    key = jax.random.PRNGKey(seed)
    sims = []  # Whole-body simulator state per recorded frame (walking G1), for videos.

    def record_frame(label):
        nonlocal worst_clearance
        _, clearance = env.compute_distances(cfg, crowd)
        worst_clearance = min(worst_clearance, float(clearance[0]))
        sims.append(jax.tree_util.tree_map(np.asarray, crowd.sim))
        history["time"].append(float(crowd.step_count[0])*cfg.dt)
        history["state"].append(np.asarray(state).copy())
        history["centers"].append(np.asarray(crowd.human_positions[0]).copy())
        history["status"].append(label)
        history["active_obstacles"].append(np.zeros(cfg.num_humans, dtype=bool))

    record_frame("running")
    for k in range(cfg.max_steps):
        observation = observe_state(navigation_state)
        obs = observation[2]
        start = time.perf_counter()
        try:
            action, diagnostics = action_fn(observation)
        except RuntimeError as error:
            error.add_note(f"Controller failure: robot={robot}, seed={seed}, "
                           f"step={k} (zero-based), state={np.asarray(state).tolist()}")
            raise
        action.block_until_ready()
        # Includes nominal generation and QP filtering.
        solve_ms = (time.perf_counter()-start)*1000
        nominal, result = diagnostics["nominal"], diagnostics["qp"]
        obs = obs._replace(mask=diagnostics["obstacle_mask"])
        violations += int(not bool(result.initial_safe))
        used_fallback = not bool(result.valid)
        if used_fallback:
            failures += 1
            _, _, failure = _controller_failure_diagnostics(state, nominal, obs, result)
            failure["step"] = k
            infeasible_steps += 1
            # Explicit simulation fallback for every robot and hard/slack QP.
            # Holding an input is not a safety guarantee; retain checks and diagnostics.
            action = previous_action
        if k == 0 and not bool(result.initial_safe):
            status, reason = "invalid_initial_state", "initial h/psi safety conditions are not satisfied"
            break
        requested = action
        previous = state
        key, motion_key = jax.random.split(key)
        navigation_state, _, done, metrics = advance_env(
            navigation_state, requested[None, :], motion_key)
        crowd = navigation_state
        state = crowd.robot_state[0].astype(jnp.float64)
        executed = metrics["applied_action"][0]
        previous_action = executed
        fallback_steps += int(used_fallback)
        applied_residual = np.asarray(control_residual(robot_model, previous, executed, obs, cfg.dt))
        residual = float(np.min(applied_residual))
        min_residual = min(min_residual, residual)
        slack = np.asarray(diagnostics["slack"])
        cbf_residual = applied_residual[:cfg.num_humans]
        cbf_satisfied = bool(np.all(cbf_residual >= -solver.feasibility_tolerance))
        history["active_obstacles"][-1] = (np.abs(cbf_residual+slack)
            <= solver.feasibility_tolerance) & (np.asarray(obs.mask) > .5)
        path_length += float(np.linalg.norm(np.asarray(state[:2])-np.asarray(previous[:2])))
        for name, value in dict(nominal=nominal, action=executed, requested_action=requested,
                min_residual=residual, initial_safe=bool(result.initial_safe),
                kkt_residual=result.kkt_residual,
                solve_ms=solve_ms, qp_valid=bool(result.valid), fallback=used_fallback,
                solver_status=result.solver_status, slack=slack, cbf_satisfied=cbf_satisfied,
                min_cbf_residual=float(np.min(cbf_residual)),
                min_relaxed_cbf_residual=float(np.min(cbf_residual+slack)),
                min_input_residual=float(np.min(applied_residual[-2*robot_model.control_dim:]))).items():
            history[name].append(np.asarray(value).copy())
        record_frame("running")
        if bool(metrics["collision"][0]):
            status, reason = "collision", "physical envelopes overlap at an environment step"
            break
        if "fall" in metrics and bool(metrics["fall"][0]):
            status, reason = "fall", "the walking robot fell (pelvis below the fall height)"
            break
        if bool(metrics["physical_state_limit"]):
            status = "state_limit"
            if robot == "double_integrator":
                reason = "double-integrator speed limit exceeded or state became nonfinite during integration"
            else:
                reason = ("humanoid total speed or body velocity limit exceeded during integration" if robot == "humanoid"
                          else "quadrotor speed, altitude, tilt or thrust limit exceeded during integration")
            break
        if bool(done[0]):
            status = "success" if bool(metrics["success"][0]) else "timeout"
            reason = "goal reached under the original distance criterion" if status == "success" else "environment step limit"
            break
    history["status"][-1] = status
    width = robot_model.control_dim
    history = {k: np.asarray(v) for k, v in history.items()}
    for name in ["nominal", "action", "requested_action"]:
        history[name] = history[name].reshape((-1, width))
    history["kkt_residual"] = history["kkt_residual"].reshape((-1, 3))
    history["slack"] = history["slack"].reshape((-1, cfg.num_humans))
    history["sim"] = sims
    finite = lambda value: float(value) if np.isfinite(value) else None
    dist, _ = env.compute_distances(cfg, crowd)
    integration_dt = cfg.integration_dt
    summary = dict(robot=robot, scenario=scenario, seed=seed, status=status, reason=reason,
        steps=len(history["action"]), min_clearance=finite(worst_clearance),
        min_constraint_residual=finite(min_residual), qp_failures=failures,
        qp_infeasible_steps=infeasible_steps, fallback_steps=fallback_steps,
        initial_condition_violation_steps=violations, failure_diagnostics=failure,
        goal_distance=float(dist[0]), path_length=path_length,
        mean_solve_ms=finite(np.mean(history["solve_ms"])) if len(history["solve_ms"]) else None,
        dt=cfg.dt, integration_dt=integration_dt, crowd_dt=cfg.dt,
        max_steps=cfg.max_steps, goal_tolerance=cfg.goal_tolerance, num_humans=cfg.num_humans,
        clearance_sampling="environment_step",
        config={**asdict(robot_model), "dt": cfg.dt, "solver": asdict(solver), "workspace": tuple(float(v) for v in
            [*config.env.workspace.x, *config.env.workspace.y])})
    summary.update(
        controller=str(config.controller.type)+("_slack" if use_slack else ""),
        slack_weight=config.controller.slack_weight,
        slack_steps=int(np.count_nonzero(np.any(
            history["slack"] > solver.feasibility_tolerance, axis=1))),
        slack_sum=finite(np.sum(history["slack"])),
        max_slack=finite(np.max(history["slack"])) if history["slack"].size else 0.,
        cbf_violation_steps=int(np.count_nonzero(~history["cbf_satisfied"].astype(bool))),
        **{name: finite(np.min(history[name])) if history[name].size else None for name in
           ("min_cbf_residual", "min_relaxed_cbf_residual", "min_input_residual")})
    return (summary, history, np.asarray(goal), crowd), cfg, robot_model


def _render_controller_frame(cfg, history, index, crowd, robot, robot_model, render, subframe=None):
    """Adapt controller states to the shared renderer."""
    import jax.numpy as jnp

    def recorded(index):
        state = jnp.asarray(history["state"][index])
        frame_state = crowd._replace(robot_state=state[None, :], sim=history["sim"][index])
        return frame_state._replace(
            human_positions=jnp.asarray(history["centers"][index])[None, ...],
            step_count=jnp.array([round(float(history["time"][index])/cfg.dt)], jnp.int32))

    qp_viz = dict(topk_ids=np.flatnonzero(history["active_obstacles"][index]),
                  lookahead_distance=robot_model.lookahead if robot == "unicycle" else 0.)
    walking = {} if subframe is None else dict(subframe=subframe, previous=recorded(index-1))
    return render(cfg, recorded(index), status=str(history["status"][index]),
        robot_traj=history["state"][:index+1, :2], qp_viz=qp_viz, robot_type=robot, **walking)


def _save_controller_video(path, cfg, history, crowd, robot, robot_model):
    from env import frame_renderer
    from env.jax_env.jax_render import StepFrames

    render, per_step = frame_renderer(cfg)
    # Rendered lazily to limit memory use.
    frames = StepFrames(len(history["state"]), per_step, lambda index, subframe: _render_controller_frame(
        cfg, history, index, crowd, robot, robot_model, render, subframe))
    save_video(path, frames, fps=per_step/cfg.dt)


def _controller_evaluation_metrics(result):
    """Map controller episode results to shared evaluation metrics."""
    status = result["status"]
    return dict(status=status,
        # Controller return is not comparable to RL return.
        mean_return=None, std_return=None,
        success_rate=float(status == "success"),
        collision_rate=float(status == "collision"),
        timeout_rate=float(status == "timeout"),
        failure_rate=float(status not in {"success", "collision", "timeout"}),
        mean_episode_length=float(result["steps"]),
        mean_min_clearance=result["min_clearance"],
        std_min_clearance=0.0 if result["min_clearance"] is not None else None,
        qp_failures=result["qp_failures"], mean_solve_ms=result["mean_solve_ms"],
        infeasible_rate=float(result["qp_infeasible_steps"] > 0), fallback_steps=result["fallback_steps"])


def evaluate_controller(config, output, *, visualize=False, seeds=None, episodes=1):
    from utils import configure_jax_platform_for_device, validate_jax_backend_for_device

    platform = configure_jax_platform_for_device(config.device)
    import jax
    jax.config.update("jax_enable_x64", True)
    if platform != "auto":
        jax.config.update("jax_platforms", platform)
    validate_jax_backend_for_device(jax, config.device)

    from trainer.evaluation import eval_seed_values, safe_mean_std, paper_metric_summary

    setup = _prepare_controller(config)
    seed_values = eval_seed_values(episodes, [int(config.seed)] if seeds is None else seeds)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, output/"config.yaml", resolve=True)
    controller = str(config.controller.type)+("_slack" if config.controller.slack_weight > 0 else "")
    results = []
    episode_path = output/"episodes.jsonl"
    episode_path.write_text("")
    for index, seed in enumerate(seed_values):
        episode_config = OmegaConf.merge(config, {"seed": int(seed)})
        (result, history, goal, crowd), cfg, robot_model = _run_controller_episode(
            episode_config, setup=setup)
        results.append(result)
        with episode_path.open("a") as episode_log:
            episode_log.write(json.dumps(result, allow_nan=False)+"\n")
        if (index+1) % 10 == 0:
            print(f"{controller}: completed {index+1}/{len(seed_values)} episodes", flush=True)
        if visualize:
            video_dir = output/f"visualize_{controller}"
            video_dir.mkdir(parents=True, exist_ok=True)
            filename = f"episode_{index:04d}_seed_{int(seed)}_{result['status']}.mp4"
            _save_controller_video(video_dir/filename, cfg, history, crowd, result["robot"], robot_model)
            print(f"Video: {video_dir/filename}")

    episode_metrics = [_controller_evaluation_metrics(result) for result in results]
    metrics = dict(episode_metrics[0])
    if len(results) > 1:
        statuses = {result["status"] for result in results}
        metrics["status"] = results[0]["status"] if len(statuses) == 1 else "mixed"
        for key in ("success_rate", "collision_rate", "timeout_rate", "failure_rate", "infeasible_rate", "mean_episode_length"):
            metrics[key] = float(np.mean([m[key] for m in episode_metrics]))
        metrics["mean_min_clearance"], metrics["std_min_clearance"] = safe_mean_std(
            [np.nan if r["min_clearance"] is None else r["min_clearance"] for r in results])
        metrics["qp_failures"] = sum(r["qp_failures"] for r in results)
        metrics["fallback_steps"] = sum(r["fallback_steps"] for r in results)
        timed = [r for r in results if r["mean_solve_ms"] is not None]
        steps = sum(r["steps"] for r in timed)
        metrics["mean_solve_ms"] = (sum(r["mean_solve_ms"]*r["steps"] for r in timed)/steps
                                    if steps else None)
    metrics.update(paper_metric_summary(
        [r["status"] == "success" for r in results],
        np.asarray([r["steps"] for r in results]),
        np.asarray([np.nan if r["min_clearance"] is None else r["min_clearance"] for r in results]),
        float(config.env.dt)))
    if setup["cfg"].robot_sim is not None:  # Whole-body robot: falls are also counted in failure_rate.
        metrics["fall_rate"] = float(np.mean([r["status"] == "fall" for r in results]))
    steps = sum(r["steps"] for r in results)
    metrics.update(
        slack_steps=sum(r["slack_steps"] for r in results),
        cbf_violation_steps=sum(r["cbf_violation_steps"] for r in results),
        mean_slack=sum(r["slack_sum"] for r in results)/steps if steps else None,
        max_slack=max(r["max_slack"] for r in results))
    for name in ("min_cbf_residual", "min_relaxed_cbf_residual", "min_input_residual"):
        values = [r[name] for r in results if r[name] is not None]
        metrics[name] = min(values) if values else None
    metrics["slack_step_rate"] = metrics["slack_steps"]/steps if steps else None
    metrics["cbf_violation_rate"] = metrics["cbf_violation_steps"]/steps if steps else None
    aggregate = {"num_controllers": 1}
    if len(results) > 1:
        aggregate["num_episodes"] = len(results)
    for key in ("mean_return", "success_rate", "collision_rate", "timeout_rate", "failure_rate", "infeasible_rate", "mean_min_clearance"):
        aggregate[f"mean_{key}"] = metrics[key]
    results_path = output/"eval_results.json"
    results_path.write_text(json.dumps({controller: metrics, "aggregate": aggregate},
        indent=2, allow_nan=False)+"\n")
    print(f"{controller}: {json.dumps(metrics, allow_nan=False)}")
    print(f"Results: {results_path}")
    if any(r["status"] in {"controller_failure", "infeasible", "invalid_initial_state", "collision", "state_limit",
                           "fall"} for r in results):
        raise SystemExit(1)
    return results[0] if len(results) == 1 else results


def split_overrides(arguments):
    """Command-line `key=value` arguments -> (environment name or None, other overrides).

    `env=NAME` selects another environment, as in training; the rest change saved settings.
    """
    env, overrides = None, []
    for argument in arguments:
        key, separator, value = argument.partition("=")
        if not separator or not key or key.startswith("-"):
            raise ValueError(f"expected key=value, got {argument!r}")
        if key == "env":
            env = value
        else:
            overrides.append(argument)
    return env, overrides


def evaluation_config(config, env=None, overrides=()):
    """The run's saved configuration, optionally evaluated in another environment.

    Unlike Hydra in training, the run's saved settings are the starting point, so a run is
    evaluated with what it was trained with. env names a file in config/env; its own settings
    (not those it inherits through `defaults`) replace the run's, so the run's task settings
    (crowd, workspace, episode length, robot limits) are kept. For example env=mujoco_social_nav
    evaluates a run trained on the analytic model with MuJoCo physics (the walking G1 for the
    humanoid). overrides are key=value pairs applied last.
    Returns (config, label), where label names the changed evaluation (None if unchanged).
    """
    labels = []
    config = copy.deepcopy(config)
    OmegaConf.set_struct(config, False)  # New keys such as env.simulation are allowed.
    if env:
        path = Path(__file__).resolve().parents[1] / "config" / "env" / f"{env}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"env={env}: no {path}")
        settings = OmegaConf.load(path)
        settings.pop("defaults", None)
        config = OmegaConf.merge(config, {"env": settings})
        labels.append(str(env))
    if overrides:
        for override in overrides:
            if "=" not in override:
                raise ValueError(f"expected key=value, got {override!r}")
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
        labels.append("_".join(override.replace("=", "-") for override in overrides))
    return config, ("__".join(labels).replace("/", "-") if labels else None)


class Evaluator:
    def __init__(self, save_dir, visualize=False, device=None, seeds=None, episodes=None, env=None, overrides=()):
        self.save_dir = Path(save_dir)
        self.visualize = bool(visualize)
        self.seeds = seeds
        self.config, label = evaluation_config(OmegaConf.load(self.save_dir / "config.yaml"), env, overrides)
        # Evaluations in a changed environment are written next to, not over, the run's own results.
        self.output_dir = self.save_dir if label is None else self.save_dir / f"eval_{label}"
        if label is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(self.config, self.output_dir / "config.yaml")
            print(f"Evaluating in a changed environment ({label}); results in {self.output_dir}", flush=True)
        self.is_controller = "controller" in self.config and "model" not in self.config
        if not self.is_controller and "cbf_rl" not in self.config.trainer:
            # Older checkpoints identified CBF-RL by a positive filter reward weight.
            legacy_reward = self.config.trainer.safety_filter.get("reward")
            enabled = legacy_reward is not None and legacy_reward.weight > 0
            self.config.trainer.cbf_rl = {"enabled": enabled}
            print(f"Loaded legacy checkpoint configuration: trainer.cbf_rl.enabled={enabled}", flush=True)
        self.episodes = int((1 if self.is_controller else 50) if episodes is None else episodes)
        from env import env_backend
        backend = env_backend(self.config)
        if backend not in ("jax", "mjx", "crax_mjx"):
            raise ValueError(f"Unsupported environment backend {backend!r}; use jax, mjx or crax_mjx")
        if self.visualize and backend == "crax_mjx":
            # Select renderer before importing MuJoCo.
            os.environ.setdefault("MUJOCO_GL", "osmesa")
        if device:
            self.config.device = device
        # Configure device/precision before importing JAX.
        from utils import configure_jax_platform_for_device
        configure_jax_platform_for_device(self.config.device)

    def evaluate_one_ckpt(self, checkpoint):
        from model import get_model_module, prepare_robot_policy
        from utils import load_jax_checkpoint
        from env import make_env
        from trainer.evaluation import evaluate_env
        from controller import make_safety_filter

        checkpoint = Path(checkpoint)
        params = load_jax_checkpoint(checkpoint)["params"]
        module = get_model_module(self.config.model)
        robot = prepare_robot_policy(self.config)
        env = make_env(self.config, robot=robot)
        env_cfg = env.config_from_omegaconf(self.config, robot=robot)
        robot_kwargs = dict(robot=robot)
        if self.config.model.type in {"barriernet_gnn", "barriernet_mlp"}:
            robot_kwargs["control_dt"] = env_cfg.dt
        hparams = module.hparams_from_config(self.config.model, self.config.model.critic,
                                             act_dim=robot.control_dim, **robot_kwargs)
        video_dir = self.output_dir/f"visualize_{checkpoint.stem}" if self.visualize else None
        return evaluate_env(env, params, hparams, env_cfg, module,
                            episodes=self.episodes, seeds=self.seeds, video_dir=video_dir,
                            safety_filter=make_safety_filter(self.config, env_cfg, evaluation=True))

    def eval_all_ckpts(self, checkpoint=None):
        if self.is_controller:
            if checkpoint is not None:
                raise ValueError("CBF-QP controller evaluation does not use a checkpoint")
            return evaluate_controller(self.config, self.output_dir, visualize=self.visualize,
                                       seeds=self.seeds, episodes=self.episodes)
        paths = [Path(checkpoint)] if checkpoint else sorted(
            self.save_dir.glob("ckpt_*.pkl"), key=lambda path: int(path.stem.split("_")[-1]))
        if not paths:
            raise FileNotFoundError(f"No checkpoints in {self.save_dir}")
        results = {}
        for path in paths:
            results[path.name] = self.evaluate_one_ckpt(path)
            print(f"{path.name}: {json.dumps(results[path.name])}")
        aggregate = {"num_checkpoints": len(paths)}
        for key in ("mean_return", "success_rate", "collision_rate", "timeout_rate", "qp_failure_rate", "fall_rate",
                    "mean_min_clearance"):
            if not all(key in metrics for metrics in results.values()):
                continue  # fall_rate exists for whole-body robots only.
            values = [metrics[key] for metrics in results.values() if metrics[key] is not None]
            aggregate[f"mean_{key}"] = float(np.mean(values)) if values else None
        results["aggregate"] = aggregate
        output = self.output_dir / "eval_results.json"
        output.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Results: {output}")
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "key=value arguments change the saved run configuration for this evaluation: env=NAME evaluates "
        "in another environment from config/env (e.g. env=mujoco_social_nav, the walking G1 for the "
        "humanoid) and keeps the run's task settings; other keys change single settings, e.g. "
        "env.safety_margin=0.08. Such evaluations are written to RUN_DIR/eval_<changes>/."))
    parser.add_argument("--save-dir", required=True, help="Run containing config.yaml (and checkpoints for RL)")
    parser.add_argument("--checkpoint", default="", help="One checkpoint; otherwise evaluate all")
    parser.add_argument("--seeds", default="", help="Comma-separated seeds; RL defaults to 100,...,1000, controller to config.seed")
    parser.add_argument("--episodes", type=int, default=None, help="Episodes per base seed; default 50 for RL, 1 for controller")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--visualize", action="store_true", help="Render evaluation episodes as MP4 videos")
    parser.add_argument("overrides", nargs="*", metavar="key=value",
                        help="Evaluate with changed settings, e.g. env=mujoco_social_nav env.safety_margin=0.08")
    args = parser.parse_intermixed_args()
    try:
        env, overrides = split_overrides(args.overrides)
    except ValueError as error:
        parser.error(str(error))
    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()] if args.seeds else None
    Evaluator(args.save_dir, args.visualize, args.device, seeds, args.episodes,
              env=env, overrides=overrides).eval_all_ckpts(args.checkpoint or None)
