"""scripts/eval.py key=value arguments: evaluate a saved run in another environment without touching its settings."""
import pytest
from omegaconf import OmegaConf

from conftest import compose_config


def test_mujoco_environment_keeps_the_task_and_switches_the_physics():
    from env import env_backend, robot_body
    from scripts.eval import evaluation_config

    saved = compose_config("robot=humanoid", "env.humans.num_humans=12", "env.max_steps=250")
    config, label = evaluation_config(saved, "mujoco_social_nav")
    assert label == "mujoco_social_nav"
    assert (env_backend(saved), env_backend(config)) == ("jax", "mjx") and robot_body(config) == "g1"
    assert config.env.humans.num_humans == 12 and config.env.max_steps == 250      # the run's task settings
    assert config.robot == saved.robot and config.model == saved.model
    assert OmegaConf.to_container(config.env.simulation) == {"humanoid_body": "g1", "physics_dt": None}


def test_overrides_apply_last_and_name_the_evaluation():
    from scripts.eval import evaluation_config

    saved = compose_config("robot=humanoid")
    config, label = evaluation_config(saved, "mujoco_social_nav",
                                      ["env.safety_margin=0.08", "env.simulation.humanoid_body=reduced"])
    assert config.env.safety_margin == 0.08 and config.env.simulation.humanoid_body == "reduced"
    assert label == "mujoco_social_nav__env.safety_margin-0.08_env.simulation.humanoid_body-reduced"
    unchanged, label = evaluation_config(saved)
    assert unchanged == saved and label is None


def test_bad_arguments_are_rejected():
    from scripts.eval import evaluation_config

    saved = compose_config("robot=humanoid")
    with pytest.raises(FileNotFoundError, match="env=missing_env"):
        evaluation_config(saved, "missing_env")
    with pytest.raises(ValueError, match="key=value"):
        evaluation_config(saved, None, ["env.safety_margin"])


def test_command_line_key_values_select_the_environment_and_settings():
    from scripts.eval import split_overrides

    assert split_overrides(["env=mujoco_social_nav", "env.safety_margin=0.08"]) == (
        "mujoco_social_nav", ["env.safety_margin=0.08"])
    assert split_overrides([]) == (None, [])
    for bad in ("env.safety_margin", "=1", "--env=mujoco_social_nav"):
        with pytest.raises(ValueError, match="key=value"):
            split_overrides([bad])
