"""Configured robot models."""
from .base import Robot, RobotStep, angle_normalize
from .single_integrator import SingleIntegratorRobot
from .double_integrator import DoubleIntegratorRobot
from .unicycle import UnicycleRobot
from .quadrotor import QuadrotorRobot
from .humanoid import HumanoidRobot


_ROBOT_CLASSES = {cls.robot_type: cls for cls in (
    SingleIntegratorRobot, UnicycleRobot, DoubleIntegratorRobot, HumanoidRobot, QuadrotorRobot
)}


def make_robot(config):
    name = str(config.robot.type).strip().lower()
    if name not in _ROBOT_CLASSES:
        raise ValueError(f"unsupported robot type {name!r}; expected one of {tuple(_ROBOT_CLASSES)}")
    return _ROBOT_CLASSES[name].from_config(config)


__all__ = ['Robot', 'RobotStep', 'SingleIntegratorRobot', 'DoubleIntegratorRobot', 'UnicycleRobot',
           'QuadrotorRobot', 'HumanoidRobot', 'make_robot', 'angle_normalize']
