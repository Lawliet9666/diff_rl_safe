"""JAX-only model package and lazy policy selection."""

from importlib import import_module


_MODEL_MODULES = {
    "barriernet_gnn": "model.barriernet_gnn",
    "barriernet_mlp": "model.barriernet_mlp",
    "diff_cvar_gnn": "model.diff_cvar_gnn",
    "diff_cvar_mlp": "model.diff_cvar_mlp",
    "ppo_gnn": "model.ppo_gnn",
    "ppo_mlp": "model.ppo_mlp",
}


def get_model_module(model_cfg):
    model_type = str(model_cfg.get("type") if isinstance(model_cfg, dict) else model_cfg.type)
    module_name = _MODEL_MODULES.get(model_type)
    if module_name is None:
        raise ValueError(f"unsupported model.type={model_type!r}; expected one of {tuple(_MODEL_MODULES)}")
    return import_module(module_name)


def make_action_fn(params, hparams, policy_action_mean_fn, policy_action_to_env_action_fn):
    """Wrap deterministic inference as action_fn(obs) -> (action, info)."""
    def generate_action(observation, **kwargs):
        policy_action = policy_action_mean_fn(params, hparams, observation, **kwargs)
        action = policy_action_to_env_action_fn(params, policy_action)
        return action, {"policy_action": policy_action}

    return generate_action


__all__ = ["get_model_module", "make_action_fn", "prepare_robot_policy"]


def prepare_robot_policy(config):
    """Resolve Robot-derived policy dimensions and validate model support."""
    from omegaconf import open_dict
    from env import JAX_TASK_BACKENDS, env_backend
    from env.robots import make_robot
    robot = make_robot(config)
    if robot.robot_type not in {"single_integrator", "unicycle"}:
        if config.model.type not in {"barriernet_gnn", "barriernet_mlp", "ppo_mlp", "ppo_gnn"}:
            raise ValueError("New RL robots require BarrierNet or PPO GNN/MLP")
        if env_backend(config) not in JAX_TASK_BACKENDS:
            raise ValueError("New RL robots currently require the JAX SocialNav task (analytic or MuJoCo MJX)")
        if (robot.robot_type == "humanoid" and config.model.type not in {"ppo_mlp", "ppo_gnn"}
                and robot.barrier not in {"distance", "clearance"}):
            raise ValueError("Humanoid RL currently requires the distance or clearance HOCBF")
    with open_dict(config):
        model = config.model
        model.obs_frame_dim = robot.observation_frame_dim(int(model.num_humans))
        model.obs_dim = int(model.history_len) * model.obs_frame_dim
    return robot
