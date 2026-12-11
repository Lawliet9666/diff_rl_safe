"""MuJoCo MJX robot physics and videos for the JAX SocialNav task (env=mujoco_social_nav)."""
import os
import sys

if sys.platform.startswith("linux"):
    # Headless offscreen rendering. MuJoCo reads these when it is first imported.
    os.environ.setdefault("MUJOCO_GL", "egl")
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", os.environ["CUDA_VISIBLE_DEVICES"])

from .g1_walking import make_walking_g1  # noqa: E402
from .mjx_physics import SUPPORTED_ROBOTS, make_mjx_robot_step  # noqa: E402

__all__ = ["SUPPORTED_ROBOTS", "make_mjx_robot_step", "make_walking_g1"]
