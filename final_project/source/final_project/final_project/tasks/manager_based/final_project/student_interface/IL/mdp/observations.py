"""Observation terms for the IL pick-and-place policy (privileged scene state).

These give the BC policy the same task-relevant information the scripted expert uses: where the
cube is, where to place it, and (for L2/L3) the target's orientation. All are expressed in the
robot root frame so they are translation/rotation invariant to the base.
"""

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms


def object_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Cube position expressed in the robot root frame. Shape (num_envs, 3)."""
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    pos, _ = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, obj.data.root_pos_w)
    return pos


def target_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_platform"),
) -> torch.Tensor:
    """Target-platform position expressed in the robot root frame. Shape (num_envs, 3)."""
    robot = env.scene[robot_cfg.name]
    target = env.scene[target_cfg.name]
    pos, _ = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, target.data.root_pos_w)
    return pos


def target_orientation_cos_sin(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_platform"),
) -> torch.Tensor:
    """Target-platform yaw encoded as (cos, sin). Shape (num_envs, 2).

    Constant for L1 (fixed yaw); informative for L2/L3 where the platform yaw is randomized.
    """
    q = env.scene[target_cfg.name].data.root_quat_w  # (w, x, y, z)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
