"""Success termination for the IL pick-and-place task.

Used to mark/auto-export successful demonstrations during data collection (the recorder reads a
termination term named ``success``). It checks the graded quantities: the cube is resting on the
target platform within the position tolerance (and, for L2/L3, the yaw tolerance).
"""

from __future__ import annotations

import math

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

# Geometry (see env/il_eval_env.py): platform 10x10x5 cm, cube 5 cm.
_PLATFORM_HALF_HEIGHT = 0.025
_CUBE_HALF_HEIGHT = 0.025


def _yaw(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def cube_placed_on_target(
    env: ManagerBasedRLEnv,
    pos_threshold: float = 0.05,
    height_threshold: float = 0.04,
    yaw_threshold_deg: float = 15.0,
    vel_threshold: float = 0.05,
    require_yaw: bool = False,
    require_release: bool = True,
    finger_open_threshold: float = 0.038,
    finger_joint_names: str = "panda_finger.*",
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_platform"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """True where the cube is resting on the target platform within tolerance.

    Requires horizontal distance < ``pos_threshold``, height close to the platform top, and the
    cube settled (low linear velocity) so a still-gripped or mid-air cube does not count. When
    ``require_yaw`` (L2/L3) the cube yaw must also match the target within ``yaw_threshold_deg``
    (wrapped to the cube's 90° symmetry).

    ``require_release`` (on by default) additionally demands the gripper has actually let go:
    the Franka fingers must be open past ``finger_open_threshold``. The open command is 0.04, so
    the default 0.038 requires the gripper to be essentially fully open — a cube still in the
    gripper's grasp reads well below this. Without it the term fires the instant the cube is set
    down *while still gripped* (the held cube is also low-velocity), ending the episode before
    release and cutting the gripper-open action out of recorded demos.
    """
    cube = env.scene[cube_cfg.name]
    target = env.scene[target_cfg.name]
    cube_pos = cube.data.root_pos_w
    target_pos = target.data.root_pos_w

    xy_err = torch.linalg.norm(cube_pos[:, :2] - target_pos[:, :2], dim=-1)
    rest_z = target_pos[:, 2] + _PLATFORM_HALF_HEIGHT + _CUBE_HALF_HEIGHT
    z_err = torch.abs(cube_pos[:, 2] - rest_z)
    settled = torch.linalg.norm(cube.data.root_lin_vel_w, dim=-1) < vel_threshold

    placed = (xy_err < pos_threshold) & (z_err < height_threshold) & settled

    if require_release:
        # Resolve finger joints by name here (not via robot_cfg.joint_ids): this term is also
        # called directly in play.py, where it never passes through the TerminationManager and
        # so SceneEntityCfg.joint_ids is left unresolved (defaults to all joints).
        robot = env.scene[robot_cfg.name]
        finger_ids, _ = robot.find_joints(finger_joint_names)
        finger_pos = robot.data.joint_pos[:, finger_ids]
        released = finger_pos.mean(dim=-1) > finger_open_threshold
        placed = placed & released

    if require_yaw:
        yaw_diff = _yaw(cube.data.root_quat_w) - _yaw(target.data.root_quat_w)
        # wrap into (-45, 45] deg for the cube's 4-fold symmetry
        yaw_err = torch.remainder(yaw_diff + math.pi / 4, math.pi / 2) - math.pi / 4
        placed = placed & (torch.abs(yaw_err) < math.radians(yaw_threshold_deg))

    return placed
