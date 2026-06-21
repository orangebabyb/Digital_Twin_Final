# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-step target poses for the scripted pick-and-place expert.

Shared by ``play_expert.py`` (visualization) and ``collect_demos.py`` (data collection) so the
two stay in sync. Computes, from the live scene state, the four poses the state machine needs:
the grasp pose, a reachable lift waypoint, the tilted place pose (extends reach to the far
target), and a near-flat set-down pose (lays the cube flat for correct yaw before release).
"""

from __future__ import annotations

import torch
from isaaclab.utils.math import quat_from_angle_axis, quat_mul

# Geometry (see env/il_eval_env.py): platform 10x10x5 cm, cube 5 cm.
_PLATFORM_HALF_HEIGHT = 0.025
_CUBE_HALF_HEIGHT = 0.025

# Adaptive-tilt reach window (m): below LO the gripper stays flat; at/above HI it uses the full
# max tilt. The Franka's top-down reach maxes out ~0.77 m, so targets past that need the hand
# pitched toward them to extend horizontal reach.
_TILT_REACH_LO = 0.72
_TILT_REACH_HI = 0.97


def yaw_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Extract yaw (rotation about world Z, rad) from a (w, x, y, z) quaternion batch."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def compute_targets(
    scene,
    origins: torch.Tensor,
    grasp_quat: torch.Tensor,
    z_axis: torch.Tensor,
    max_tilt: torch.Tensor,
    flatten_factor: float,
    lift_clearance: float,
) -> dict:
    """Return the expert's target poses + diagnostics for the current step.

    Args:
        scene: the env ``InteractiveScene`` (provides cube / source / target / robot).
        origins: per-env world origins (num_envs, 3) to convert to robot-root frame.
        grasp_quat: top-down grasp quaternion (num_envs, 4) in (w, x, y, z).
        z_axis: world +Z per env (num_envs, 3) for the yaw rotation.
        max_tilt: scalar tensor, max place tilt (rad).
        flatten_factor: fraction of the place tilt kept for the flatten/set-down pose.
        lift_clearance: lift-waypoint height above the taller platform (m).

    Returns a dict with ``object_pose``, ``lift_pose``, ``place_pose``, ``place_flat_pose`` (each
    (num_envs, 7) as [x,y,z, qw,qx,qy,qz]) plus ``cube_pos``, ``target_pos``, ``target_quat``,
    ``reach`` for diagnostics.
    """
    num_envs = origins.shape[0]
    device = origins.device

    # grasp target: cube center, top-down
    cube_pos = scene["cube"].data.root_pos_w - origins
    object_pose = torch.cat([cube_pos, grasp_quat], dim=-1)

    target_pos = scene["target_platform"].data.root_pos_w - origins
    target_quat = scene["target_platform"].data.root_quat_w

    # lift waypoint: straight up over the source, above the taller platform (clears L3 heights)
    source_pos = scene["source_platform"].data.root_pos_w - origins
    lift_pos = source_pos.clone()
    lift_pos[:, 2] = torch.maximum(source_pos[:, 2], target_pos[:, 2]) + lift_clearance
    lift_pose = torch.cat([lift_pos, grasp_quat], dim=-1)

    # adaptive tilt: pitch only as much as the target's distance needs
    reach = torch.linalg.norm(target_pos[:, :2], dim=-1)
    t_frac = ((reach - _TILT_REACH_LO) / (_TILT_REACH_HI - _TILT_REACH_LO)).clamp(0.0, 1.0)
    tilt = t_frac * max_tilt

    target_yaw = yaw_from_quat(target_quat)
    yaw_quat = quat_from_angle_axis(target_yaw, z_axis)
    down_yaw_quat = quat_mul(yaw_quat, grasp_quat)  # top-down + target yaw (no tilt)
    reach_dir = target_pos[:, :2] / reach.clamp_min(1e-6).unsqueeze(-1)
    tilt_axis = torch.zeros((num_envs, 3), device=device)
    tilt_axis[:, 0] = reach_dir[:, 1]  # (uy, -ux, 0): horizontal axis ⟂ reach dir
    tilt_axis[:, 1] = -reach_dir[:, 0]

    # tilted place pose: cube center, z compensated so the tilted cube's lowest corner rests
    place_pos = target_pos.clone()
    place_pos[:, 2] = target_pos[:, 2] + _PLATFORM_HALF_HEIGHT + _CUBE_HALF_HEIGHT * (torch.cos(tilt) + torch.sin(tilt))
    place_quat = quat_mul(quat_from_angle_axis(tilt, tilt_axis), down_yaw_quat)
    place_pose = torch.cat([place_pos, place_quat], dim=-1)

    # near-flat set-down pose: reduced tilt so the cube lays flat (correct yaw) without demanding
    # the unreachable fully-vertical pose at the far target
    tilt_flat = tilt * flatten_factor
    place_flat_pos = target_pos.clone()
    place_flat_pos[:, 2] = (
        target_pos[:, 2] + _PLATFORM_HALF_HEIGHT + _CUBE_HALF_HEIGHT * (torch.cos(tilt_flat) + torch.sin(tilt_flat))
    )
    place_flat_quat = quat_mul(quat_from_angle_axis(tilt_flat, tilt_axis), down_yaw_quat)
    place_flat_pose = torch.cat([place_flat_pos, place_flat_quat], dim=-1)

    return {
        "object_pose": object_pose,
        "lift_pose": lift_pose,
        "place_pose": place_pose,
        "place_flat_pose": place_flat_pose,
        "cube_pos": cube_pos,
        "target_pos": target_pos,
        "target_quat": target_quat,
        "reach": reach,
    }
