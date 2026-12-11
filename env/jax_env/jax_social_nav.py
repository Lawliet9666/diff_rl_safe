"""JAX SocialNav task for fixed-shape training rollouts; the environment name selects the robot step."""

from __future__ import annotations

from typing import NamedTuple
import math

import jax
import jax.numpy as jnp
import numpy as np

from env.observation import planar_observation, qp_scene_ids
from env.obstacle.obstacle import (
    advance_obstacles,
    ellipse_points_from_angles,
    outer_motion_bounds,
    workspace_center_radii,
)
from env.robots import Robot, angle_normalize, make_robot
from env import MUJOCO_SCENARIO, env_backend, episode_outcomes, finish_qp_failure, robot_body


def analytic_robot_step(cfg, x, u):
    """Advance one robot through one control step with its analytic model.

    Every robot step shares this contract: hold action u for cfg.dt and return
    (next state, world velocity x/y, applied action, physical state limit violated).
    """
    u = jnp.asarray(u, dtype=x.dtype)
    if cfg.integration_steps == 1:
        result = cfg.robot.step(x, u, cfg.dt)
        valid = cfg.robot.check_state_limits(result.state, cfg.state_tolerance)
        return result.state, result.velocity[:2], result.action, ~valid
    def substep(x, _):
        result = cfg.robot.step(x, u, cfg.integration_dt)
        valid = cfg.robot.check_state_limits(result.state, cfg.state_tolerance)
        return result.state, (result.velocity[:2], result.action, valid)
    x, (velocity, applied, valid) = jax.lax.scan(
        substep, x, None, length=cfg.integration_steps)
    return x, velocity[-1], applied[-1], ~jnp.all(valid)


def make_robot_step(backend, robot, dt, integration_steps, body="reduced"):
    """Return (robot_step, robot_sim): analytic model ("jax") or MuJoCo MJX ("mjx", env=mujoco_social_nav).

    robot_sim is None for the reduced models. For a whole body (body="g1", the walking
    humanoid) it builds the simulator state carried in JaxSocialNavState.sim, and the step is
    robot_step(cfg, x, u, sim) -> (the four values above, next sim, fell).
    """
    if backend == "jax":
        return analytic_robot_step, None
    if backend == "mjx":
        from env import mjx_env
        if body == "g1":
            return mjx_env.make_walking_g1(robot, dt)
        return mjx_env.make_mjx_robot_step(robot, dt / integration_steps, integration_steps), None
    raise ValueError(f"unsupported robot step {backend!r} for the JAX SocialNav task; use jax or mjx")


class JaxSocialNavConfig(NamedTuple):
    dt: float
    max_steps: int
    workspace_low: jnp.ndarray
    workspace_high: jnp.ndarray
    robot_type: str
    goal_tolerance: float
    robot_radius: float
    robot: Robot
    robot_goal_min_distance: float
    robot_goal_max_tries: int
    num_humans: int
    min_num_humans: int
    random_num_humans: bool
    human_vmax_min: float
    human_vmax_max: float
    human_radius: float
    human_init_noise_range: float
    human_max_tries: int
    human_use_gmm: bool
    gmm_weights: jnp.ndarray
    gmm_stds: jnp.ndarray
    gmm_lateral_ratio: float
    random_goal_changing: bool
    goal_change_chance: float
    end_goal_changing: bool
    end_goal_change_chance: float
    social_force_ki: float
    social_force_a: float
    social_force_b: float
    social_force_avoid_robot: bool
    social_force_avoid_robot_ratio: float
    success_reward: float
    collision_penalty: float
    discomfort_dist: float
    discomfort_penalty_factor: float
    potential_factor: float
    progress_speed_scale: float
    back_factor: float
    spin_factor: float
    omega_delta_factor: float
    constant_penalty: float
    boundary_penalty_factor: float
    boundary_buffer: float
    integration_steps: int
    state_tolerance: float
    robot_step: object = analytic_robot_step
    robot_sim: object = None  # Whole-body robots: reduced state -> simulator state (see make_robot_step).
    render: object = None  # MuJoCo video settings (env=mujoco_social_nav); None: 2-D plot.

    @property
    def integration_dt(self):
        return self.dt / self.integration_steps


class JaxSocialNavState(NamedTuple):
    """Robot and crowd-navigation state."""
    robot_state: jnp.ndarray
    robot_vel: jnp.ndarray
    robot_action: jnp.ndarray
    goal_pos: jnp.ndarray
    human_positions: jnp.ndarray
    human_vels: jnp.ndarray
    human_goals: jnp.ndarray
    human_vmaxs: jnp.ndarray
    human_radii: jnp.ndarray
    human_mask: jnp.ndarray
    human_avoid_robot_mask: jnp.ndarray
    step_count: jnp.ndarray
    prev_dist_to_goal: jnp.ndarray
    episode_returns: jnp.ndarray
    episode_lengths: jnp.ndarray
    sim: object = ()  # Simulator state of a whole-body robot (walking G1); empty otherwise.


class JaxSocialNav:
    """Crowd navigation and rewards shared by the analytic and MuJoCo MJX robot steps."""

    @classmethod
    def config_from_omegaconf(cls, config, *, robot=None) -> JaxSocialNavConfig:
        def get(cfg, name, default=None):
            if isinstance(cfg, dict):
                return cfg.get(name, default)
            get_fn = getattr(cfg, "get", None)
            if callable(get_fn):
                return get_fn(name, default)
            return getattr(cfg, name, default)

        env_cfg = config.env
        robot_cfg = config.robot
        scenario = str(get(env_cfg, "scenario"))
        supported_scenarios = {"crowd_dyn_var_num_env", "real_world_env", MUJOCO_SCENARIO}
        if scenario not in supported_scenarios:
            raise ValueError(
                f"unsupported env.scenario={scenario!r}; expected one of {tuple(sorted(supported_scenarios))}"
            )
        human_cfg = env_cfg.humans
        if str(get(human_cfg, "human_policy", "social_force")) != "social_force":
            raise ValueError("JAX env v1 requires env.humans.human_policy=social_force")
        reward = env_cfg.reward
        social_force = env_cfg.social_force
        gmm = human_cfg.gmm
        workspace = env_cfg.workspace
        workspace_low = np.asarray([float(workspace.x[0]), float(workspace.y[0])], dtype=np.float32)
        workspace_high = np.asarray([float(workspace.x[1]), float(workspace.y[1])], dtype=np.float32)
        workspace_size = workspace_high - workspace_low
        if np.any(workspace_size <= 0.0):
            raise ValueError("env.workspace high bounds must be greater than low bounds")
        vmax = list(human_cfg.vmax)
        num_humans = int(human_cfg.num_humans)
        min_num_humans = int(get(human_cfg, "min_num_humans", num_humans))
        if num_humans <= 0:
            raise ValueError("env.humans.num_humans must be > 0")
        if min_num_humans < 0 or min_num_humans > num_humans:
            raise ValueError("env.humans.min_num_humans must satisfy 0 <= min_num_humans <= num_humans")
        avoid_robot_ratio = float(get(social_force, "avoid_robot_ratio", 1.0))
        if avoid_robot_ratio < 0.0 or avoid_robot_ratio > 1.0:
            raise ValueError("env.social_force.avoid_robot_ratio must satisfy 0 <= ratio <= 1")
        if robot is None:
            robot = make_robot(config)
        robot_type = robot.robot_type
        progress_speed_scale = float(reward.progress_speed_scale)
        if not np.isfinite(progress_speed_scale) or progress_speed_scale <= 0:
            raise ValueError("env.reward.progress_speed_scale must be finite and positive")
        omega_delta_factor = float(get(reward, "omega_delta_factor", 0.0))
        if omega_delta_factor < 0.0:
            raise ValueError("env.reward.omega_delta_factor must be >= 0")
        if omega_delta_factor > 0.0 and robot_type != "unicycle":
            raise ValueError("env.reward.omega_delta_factor requires robot.type=unicycle")
        dt = float(env_cfg.dt)
        max_dt = float(get(robot_cfg, "max_integration_dt", dt))
        state_tolerance = float(get(env_cfg, "state_tolerance", 1e-6))
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("env.dt must be positive")
        if not math.isfinite(max_dt) or max_dt <= 0:
            raise ValueError("robot.max_integration_dt must be positive")
        if not math.isfinite(state_tolerance) or state_tolerance <= 0:
            raise ValueError("env.state_tolerance must be positive")
        backend = env_backend(config)
        physics_dt = get(get(env_cfg, "simulation", None) or {}, "physics_dt", None)
        if backend == "mjx" and physics_dt is not None:
            # MuJoCo timestep bound; the default keeps the analytic model's substeps.
            max_dt = float(physics_dt)
            if not math.isfinite(max_dt) or max_dt <= 0:
                raise ValueError("env.simulation.physics_dt must be null or positive")
        integration_steps = max(1, math.ceil(dt/max_dt))
        body = robot_body(config)
        if body == "g1":
            from env.mjx_env.g1_walking import PHYSICS_DT
            if physics_dt is not None:
                raise ValueError(f"env.simulation.physics_dt sets the reduced body's timestep; the walking G1 "
                                 f"runs at {PHYSICS_DT} s (leave it null or set env.simulation.humanoid_body=reduced)")
            integration_steps = round(dt / PHYSICS_DT)
        robot_step, robot_sim = make_robot_step(backend, robot, dt, integration_steps, body)
        render = None
        if backend == "mjx":
            render = {str(name): value for name, value in dict(get(env_cfg, "render", None) or {}).items()}
        return JaxSocialNavConfig(
            dt=dt,
            integration_steps=integration_steps,
            robot_step=robot_step,
            robot_sim=robot_sim,
            render=render,
            state_tolerance=state_tolerance,
            max_steps=int(env_cfg.max_steps),
            workspace_low=jnp.asarray(workspace_low, dtype=jnp.float32),
            workspace_high=jnp.asarray(workspace_high, dtype=jnp.float32),
            robot_type=robot_type,
            goal_tolerance=float(env_cfg.robot_goal.tolerance),
            robot_radius=float(robot_cfg.radius),
            robot=robot,
            robot_goal_min_distance=float(env_cfg.robot_goal.min_distance),
            robot_goal_max_tries=int(env_cfg.robot_goal.max_tries),
            num_humans=num_humans,
            min_num_humans=min_num_humans,
            random_num_humans=bool(get(human_cfg, "random_num_humans", False)),
            human_vmax_min=float(vmax[0]),
            human_vmax_max=float(vmax[1]),
            human_radius=float(human_cfg.radius),
            human_init_noise_range=float(human_cfg.init_noise_range),
            human_max_tries=int(human_cfg.max_tries),
            human_use_gmm=bool(human_cfg.use_gmm),
            gmm_weights=jnp.asarray(gmm.weights, dtype=jnp.float32),
            gmm_stds=jnp.asarray(gmm.stds, dtype=jnp.float32),
            gmm_lateral_ratio=float(gmm.lateral_ratio),
            random_goal_changing=bool(get(human_cfg, "random_goal_changing", False)),
            goal_change_chance=float(np.clip(get(human_cfg, "goal_change_chance", 0.0), 0.0, 1.0)),
            end_goal_changing=bool(human_cfg.end_goal_changing),
            end_goal_change_chance=float(np.clip(get(human_cfg, "end_goal_change_chance", 1.0), 0.0, 1.0)),
            social_force_ki=float(social_force.KI),
            social_force_a=float(social_force.A),
            social_force_b=float(social_force.B),
            social_force_avoid_robot=bool(social_force.avoid_robot),
            social_force_avoid_robot_ratio=avoid_robot_ratio,
            success_reward=float(reward.success_reward),
            collision_penalty=float(reward.collision_penalty),
            discomfort_dist=float(reward.discomfort_dist),
            discomfort_penalty_factor=float(reward.discomfort_penalty_factor),
            potential_factor=float(reward.potential_factor),
            progress_speed_scale=progress_speed_scale,
            back_factor=float(get(reward, "back_factor", 0.0)),
            spin_factor=float(get(reward, "spin_factor", 0.0)),
            omega_delta_factor=omega_delta_factor,
            constant_penalty=float(reward.constant_penalty),
            boundary_penalty_factor=float(reward.boundary_penalty_factor),
            boundary_buffer=float(reward.boundary_buffer),
        )

    def reset_fn(self, env_cfg, key, num_envs):
        """Reset from a root key or per-episode keys."""
        if key.shape == (2,):
            key = jax.random.split(key, int(num_envs))
        elif key.shape != (num_envs, 2):
            raise ValueError("reset keys must have shape (2,) or (batch_size, 2)")
        return jax.vmap(lambda rng: self._reset_one(env_cfg, rng))(key)

    def step_fn(self, env_cfg, state: JaxSocialNavState, action, key, *, qp_failure=None):
        """Advance robot, obstacles and navigation outcomes."""
        cfg, rng = env_cfg, key
        if qp_failure is not None:
            action = jnp.where(jnp.asarray(qp_failure)[:, None], 0., action)
        if cfg.robot_sim is None:
            next_robot_state, robot_vel, robot_action, physical_state_limit = jax.vmap(
                lambda x, u: cfg.robot_step(cfg, x, u))(state.robot_state, action)
            sim, fell = state.sim, None
        else:  # Whole-body robot: the step also advances its simulator state and reports a fall.
            next_robot_state, robot_vel, robot_action, physical_state_limit, sim, fell = jax.vmap(
                lambda x, u, sim: cfg.robot_step(cfg, x, u, sim))(state.robot_state, action, state.sim)
        moved_state = state._replace(robot_state=next_robot_state, robot_vel=robot_vel,
                                     robot_action=robot_action, sim=sim)
        moved_state = advance_obstacles(cfg, moved_state, rng)
        bounded_state = self._clip_robot_to_outer_bounds(cfg, moved_state)
        dist_to_goal, min_clearance = self.compute_distances(cfg, bounded_state)

        motion = jax.vmap(cfg.robot.reward_motion)
        reward_motion = motion(bounded_state.robot_state, robot_action).astype(jnp.float32)
        raw_omega = motion(bounded_state.robot_state, action)[:, 1].astype(jnp.float32)
        omega_delta = jnp.zeros_like(raw_omega)
        omega_delta_penalty = jnp.zeros_like(omega_delta)
        if cfg.omega_delta_factor > 0.0:
            omega_max = cfg.robot.omega_max
            omega_delta = jnp.where(
                state.step_count <= 0, 0.0, reward_motion[:, 1] - state.robot_action[:, 1]
            )
            omega_denom = jnp.maximum(jnp.asarray(omega_max, dtype=jnp.float32), 1.0e-6)
            omega_delta_penalty = cfg.omega_delta_factor * jnp.square(omega_delta / omega_denom)
        reward, done, success, collision, timeout, fall, next_step, boundary_violation = self.reward_done(
            cfg,
            bounded_state,
            dist_to_goal,
            min_clearance,
            reward_motion,
            omega_delta_penalty,
            fell,
        )
        completed_returns = bounded_state.episode_returns + reward
        completed_lengths = bounded_state.episode_lengths + 1
        next_state = bounded_state._replace(
            step_count=next_step,
            prev_dist_to_goal=dist_to_goal.astype(jnp.float32),
            episode_returns=jnp.where(done, 0.0, completed_returns).astype(jnp.float32),
            episode_lengths=jnp.where(done, 0, completed_lengths).astype(jnp.int32),
        )
        metrics = {
            "physical_state_limit": physical_state_limit,
            "applied_action": robot_action,
            "boundary_correction": bounded_state.robot_state[:, :2]-moved_state.robot_state[:, :2],
            "success": success.astype(jnp.float32),
            "collision": collision.astype(jnp.float32),
            "timeout": timeout.astype(jnp.float32),
            "min_clearance": min_clearance.astype(jnp.float32),
            "goal_distance": dist_to_goal.astype(jnp.float32),
            "boundary_violation": boundary_violation.astype(jnp.float32),
            "robot_raw_omega": raw_omega,
            "robot_applied_omega": reward_motion[:, 1],
            "robot_omega_delta": jnp.abs(omega_delta).astype(jnp.float32),
            "robot_omega_delta_penalty": omega_delta_penalty.astype(jnp.float32),
            "episode_return": completed_returns.astype(jnp.float32),
            "episode_length": completed_lengths.astype(jnp.float32),
        }
        if fell is not None:
            metrics["fall"] = fall.astype(jnp.float32)
        if qp_failure is not None:
            # Failed solves end at the current state, before advancing the robot/crowd.
            current_goal_distance, current_clearance = self.compute_distances(cfg, state)
            metrics["goal_distance"] = jnp.where(
                qp_failure, current_goal_distance.astype(jnp.float32), metrics["goal_distance"])
            metrics["min_clearance"] = jnp.where(
                qp_failure, current_clearance.astype(jnp.float32), metrics["min_clearance"])
        return finish_qp_failure(state, next_state, reward.astype(jnp.float32),
                                 done.astype(jnp.float32), metrics, qp_failure,
                                 cfg.collision_penalty)

    def observe_fn(self, env_cfg, state, hparams=None):
        """Build policy observations with the requested human slots."""
        model_humans = int(getattr(hparams, "num_humans", env_cfg.num_humans))
        observation = planar_observation(self.planar_state(env_cfg, state), env_cfg.robot_radius, model_humans)
        if env_cfg.robot.observation_state_dim:
            observation = jnp.concatenate([observation, state.robot_state.astype(jnp.float32)], axis=1)
        return observation

    qp_scene_ids = staticmethod(qp_scene_ids)

    def snapshot_fn(self, state):
        return state

    def save_videos(self, video_dir, traces, records, env_cfg, hparams, module):
        from env.jax_env.jax_render import save_videos
        planar_traces = [[{**frame, "snapshot": self.planar_state(env_cfg, frame["snapshot"])}
                          for frame in trace] for trace in traces]
        return save_videos(video_dir, planar_traces, records, env_cfg, hparams, module)

    def _clip_robot_to_outer_bounds(self, cfg: JaxSocialNavConfig, state: JaxSocialNavState):
        outer_low, outer_high = outer_motion_bounds(cfg)
        robot_xy = jnp.clip(state.robot_state[:, 0:2], outer_low[None, :], outer_high[None, :])
        robot_state = state.robot_state.at[:, 0:2].set(robot_xy)
        return state._replace(robot_state=robot_state)

    def compute_distances(self, cfg: JaxSocialNavConfig, state: JaxSocialNavState):
        dist_to_goal = jnp.linalg.norm(state.robot_state[:, 0:2] - state.goal_pos, axis=-1)
        clearances = (
            jnp.linalg.norm(state.human_positions - state.robot_state[:, None, 0:2], axis=-1)
            - cfg.robot_radius
            - state.human_radii
        )
        clearances = jnp.where(state.human_mask > 0.5, clearances, jnp.inf)
        return dist_to_goal, jnp.min(clearances, axis=-1)

    def robot_boundary_violation(self, cfg: JaxSocialNavConfig, state: JaxSocialNavState):
        pos = state.robot_state[:, 0:2]
        low_violation = cfg.workspace_low[None, :] - cfg.boundary_buffer - pos
        high_violation = pos - (cfg.workspace_high[None, :] + cfg.boundary_buffer)
        violations = jnp.concatenate([low_violation, high_violation], axis=1)
        return jnp.maximum(jnp.max(violations, axis=1), 0.0).astype(jnp.float32)

    def navigation_done(self, cfg: JaxSocialNavConfig, state: JaxSocialNavState,
                        dist_to_goal, min_clearance, fell=None):
        """Episode end and its outcome: collision, fall (whole-body robots), goal, then timeout."""
        next_step = state.step_count + 1
        collision = min_clearance < 0.0
        fall = jnp.zeros_like(collision) if fell is None else fell & ~collision
        reached_goal = dist_to_goal < cfg.goal_tolerance
        done = collision | fall | reached_goal | (next_step >= cfg.max_steps)
        success, collision, timeout, _ = episode_outcomes(done & ~fall, reached_goal, collision)
        return (done, success, collision, timeout, fall, next_step,
                self.robot_boundary_violation(cfg, state))

    def reward_done(self,
        cfg: JaxSocialNavConfig,
        state: JaxSocialNavState,
        dist_to_goal,
        min_clearance,
        reward_motion,
        omega_delta_penalty,
        fell=None,
    ):
        done, success, collision, timeout, fall, next_step, boundary_violation = self.navigation_done(
            cfg, state, dist_to_goal, min_clearance, fell)
        discomfort = (min_clearance < cfg.discomfort_dist) & ~(collision | success | timeout | fall)
        potential = ~(collision | success | timeout | discomfort | fall)

        potential_reward = cfg.potential_factor * (state.prev_dist_to_goal - dist_to_goal)
        potential_reward = jnp.clip(
            potential_reward,
            -cfg.dt * cfg.progress_speed_scale * cfg.potential_factor,
            cfg.dt * cfg.progress_speed_scale * cfg.potential_factor,
        )
        reward = jnp.where(collision | fall, cfg.collision_penalty, 0.0)  # A fall costs as much as a collision.
        reward = jnp.where(success, cfg.success_reward, reward)
        reward = jnp.where(timeout, 0.0, reward)
        reward = jnp.where(discomfort, (min_clearance - cfg.discomfort_dist) * cfg.discomfort_penalty_factor * cfg.dt, reward)
        reward = jnp.where(potential, potential_reward, reward)

        forward_speed, yaw_rate = reward_motion[:, 0], reward_motion[:, 1]
        spin = -cfg.spin_factor * jnp.square(yaw_rate * cfg.dt)
        back = jnp.where(forward_speed < 0.0, -cfg.back_factor * jnp.abs(forward_speed), 0.0)
        boundary_penalty = cfg.boundary_penalty_factor * boundary_violation
        reward = (
            reward
            + spin
            + back
            + cfg.constant_penalty
            - boundary_penalty
            - omega_delta_penalty
        ) / 10.0
        return reward, done, success, collision, timeout, fall, next_step, boundary_violation

    def _workspace_rectangle_samples(self, cfg: JaxSocialNavConfig, rng, shape):
        unit = jax.random.uniform(rng, shape, minval=0.0, maxval=1.0, dtype=jnp.float32)
        return cfg.workspace_low + unit * (cfg.workspace_high - cfg.workspace_low)

    @staticmethod
    def planar_state(cfg, state):
        """Project the robot state to [x, y, yaw] for navigation and rendering."""
        return state._replace(robot_state=jax.vmap(cfg.robot.planar_pose)(state.robot_state))

    def _reset_one(self, cfg: JaxSocialNavConfig, rng):
        key_robot, key_theta, key_goal, key_humans, key_avoid_robot = jax.random.split(rng, 5)
        key_active = jax.random.fold_in(rng, 17)
        angle = jax.random.uniform(key_robot, (), minval=0.0, maxval=2.0 * jnp.pi, dtype=jnp.float32)
        robot_pos = ellipse_points_from_angles(cfg, angle)
        if cfg.robot_type != "single_integrator":
            robot_theta = jax.random.uniform(
                key_theta,
                (),
                minval=0.0,
                maxval=2.0 * jnp.pi,
                dtype=jnp.float32,
            )
        else:
            robot_theta = jnp.asarray(0.0, dtype=jnp.float32)

        center, radii = workspace_center_radii(cfg)
        goal_candidates = self._workspace_rectangle_samples(cfg, key_goal, (cfg.robot_goal_max_tries, 2))
        goal_valid = jnp.linalg.norm(goal_candidates - robot_pos[None, :], axis=1) >= cfg.robot_goal_min_distance
        goal_idx = jnp.argmax(goal_valid)
        fallback_goal = 2.0 * center - robot_pos
        goal_pos = jnp.where(jnp.any(goal_valid), goal_candidates[goal_idx], fallback_goal)

        init_positions = jnp.zeros((cfg.num_humans, 2), dtype=jnp.float32)
        init_goals = jnp.zeros((cfg.num_humans, 2), dtype=jnp.float32)
        init_vmaxs = jnp.zeros((cfg.num_humans,), dtype=jnp.float32)
        human_radii = jnp.full((cfg.num_humans,), cfg.human_radius, dtype=jnp.float32)
        safe_pair_dist = 2.0 * cfg.human_radius + cfg.discomfort_dist
        robot_safe_dist = 0.5 * jnp.linalg.norm(radii)
        human_outer_scale = jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float32))

        def sample_human(carry, idx):
            positions, goals, vmaxs, key = carry
            key, key_angle, key_noise, key_vmax = jax.random.split(key, 4)
            thetas = jax.random.uniform(
                key_angle,
                (cfg.human_max_tries,),
                minval=0.0,
                maxval=2.0 * jnp.pi,
                dtype=jnp.float32,
            )
            noise = jax.random.uniform(
                key_noise,
                (cfg.human_max_tries, 2),
                minval=-0.5 * cfg.human_init_noise_range,
                maxval=0.5 * cfg.human_init_noise_range,
                dtype=jnp.float32,
            )
            candidates = ellipse_points_from_angles(cfg, thetas, human_outer_scale) + noise
            candidate_goals = 2.0 * center - candidates
            previous = jnp.arange(cfg.num_humans) < idx
            dist_pos = jnp.linalg.norm(positions[None, :, :] - candidates[:, None, :], axis=2)
            dist_goals = jnp.linalg.norm(goals[None, :, :] - candidates[:, None, :], axis=2)
            clear_previous = jnp.all(
                jnp.where(
                    previous[None, :],
                    (dist_pos >= safe_pair_dist) & (dist_goals >= safe_pair_dist),
                    True,
                ),
                axis=1,
            )
            clear_robot = jnp.linalg.norm(candidates - robot_pos[None, :], axis=1) >= robot_safe_dist
            clear_goal = jnp.linalg.norm(candidates - goal_pos[None, :], axis=1) >= robot_safe_dist
            valid = clear_previous & clear_robot & clear_goal
            choice = jnp.argmax(valid)
            pos = candidates[choice]
            goal = candidate_goals[choice]
            vmax = jax.random.uniform(
                key_vmax,
                (),
                minval=cfg.human_vmax_min,
                maxval=cfg.human_vmax_max,
                dtype=jnp.float32,
            )
            positions = positions.at[idx].set(pos)
            goals = goals.at[idx].set(goal)
            vmaxs = vmaxs.at[idx].set(vmax)
            return (positions, goals, vmaxs, key), None

        (human_positions, human_goals, human_vmaxs, _key), _ = jax.lax.scan(
            sample_human,
            (init_positions, init_goals, init_vmaxs, key_humans),
            jnp.arange(cfg.num_humans),
        )
        if cfg.random_num_humans:
            active_num_humans = jax.random.randint(
                key_active,
                (),
                minval=cfg.min_num_humans,
                maxval=cfg.num_humans + 1,
                dtype=jnp.int32,
            )
        else:
            active_num_humans = jnp.asarray(cfg.num_humans, dtype=jnp.int32)
        human_mask = (jnp.arange(cfg.num_humans) < active_num_humans).astype(jnp.float32)
        human_positions = jnp.where(human_mask[:, None] > 0.5, human_positions, 0.0)
        human_goals = jnp.where(human_mask[:, None] > 0.5, human_goals, 0.0)
        human_vmaxs = jnp.where(human_mask > 0.5, human_vmaxs, 0.0)
        if cfg.social_force_avoid_robot:
            human_avoid_robot_mask = jax.random.bernoulli(
                key_avoid_robot,
                p=cfg.social_force_avoid_robot_ratio,
                shape=(cfg.num_humans,),
            ).astype(jnp.float32)
            human_avoid_robot_mask = jnp.where(human_mask > 0.5, human_avoid_robot_mask, 0.0)
        else:
            human_avoid_robot_mask = jnp.zeros((cfg.num_humans,), dtype=jnp.float32)
        pose = jnp.asarray([robot_pos[0], robot_pos[1], angle_normalize(robot_theta)], dtype=jnp.float32)
        robot_state = cfg.robot.initial_state(pose)
        robot_action = jnp.zeros((cfg.robot.control_dim,), dtype=robot_state.dtype)
        robot_vel = jnp.zeros((2,), dtype=robot_state.dtype)
        prev_dist = jnp.linalg.norm(robot_pos - goal_pos)
        return JaxSocialNavState(
            robot_state=robot_state,
            robot_vel=robot_vel,
            robot_action=robot_action,
            goal_pos=goal_pos,
            human_positions=human_positions,
            human_vels=jnp.zeros_like(human_positions),
            human_goals=human_goals,
            human_vmaxs=human_vmaxs,
            human_radii=human_radii,
            human_mask=human_mask,
            human_avoid_robot_mask=human_avoid_robot_mask,
            step_count=jnp.asarray(0, dtype=jnp.int32),
            prev_dist_to_goal=prev_dist.astype(jnp.float32),
            episode_returns=jnp.asarray(0.0, dtype=jnp.float32),
            episode_lengths=jnp.asarray(0, dtype=jnp.int32),
            sim=() if cfg.robot_sim is None else cfg.robot_sim(robot_state),
        )
