"""The analytic environment must keep reproducing rollouts recorded before the robot step was made selectable.

Regenerate the reference (only when a behaviour change is intended) with:
    python tests/test_analytic_reference.py
"""
from pathlib import Path

import numpy as np
import pytest

from conftest import ROBOTS, build_env, rollout

REFERENCE = Path(__file__).parent / "data" / "analytic_reference.npz"
OVERRIDES = ("env.humans.num_humans=6",)
# Limits the reference was recorded with: the humanoid's yaw-rate limit was 1.57 rad/s before it
# was set to the G1 velocity tracker's 1.0 rad/s.
RECORDED = {"humanoid": ("robot.omega_max=1.57",)}
# Robot quantities do not depend on the crowd; crowd-dependent ones are float32 and get a looser bound.
TOLERANCE = dict(robot_state=1e-6, robot_vel=1e-6, robot_action=1e-6, human_positions=1e-4,
                 observation=1e-4, reward=1e-5, done=0., physical_state_limit=0.)


def record(robot_type):
    _, robot, env, env_cfg = build_env(f"robot={robot_type}", *OVERRIDES, *RECORDED.get(robot_type, ()))
    return rollout(env, env_cfg, robot)


@pytest.mark.parametrize("robot_type", ROBOTS)
def test_analytic_rollout_matches_reference(robot_type):
    reference = np.load(REFERENCE)
    for name, value in record(robot_type).items():
        expected = reference[f"{robot_type}/{name}"]
        assert value.shape == expected.shape and value.dtype == expected.dtype, name
        np.testing.assert_allclose(value.astype(np.float64), expected.astype(np.float64),
                                   rtol=0., atol=TOLERANCE[name], err_msg=f"{robot_type}/{name}")


if __name__ == "__main__":
    arrays = {f"{robot_type}/{name}": value for robot_type in ROBOTS
              for name, value in record(robot_type).items()}
    REFERENCE.parent.mkdir(exist_ok=True)
    np.savez_compressed(REFERENCE, **arrays)
    print(f"Wrote {REFERENCE} ({REFERENCE.stat().st_size / 1024:.0f} KB, {len(arrays)} arrays)")
