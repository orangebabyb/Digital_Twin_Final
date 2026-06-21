# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scripted pick-and-place expert state machine for the Franka IL task.

Task-space (IK) finite state machine that produces a **smooth, velocity-limited** end-effector
reference — designed to make clean behavior-cloning demonstrations. Rather than snapping the IK
target between waypoints (which makes the arm decelerate to a stop at each one and dwell there),
the commanded pose advances a small capped step toward the active waypoint every control tick,
and state transitions fire the instant the reference reaches a via-point. The only dwell times
are the physically necessary gripper close/open settles (tip 6). The result is near-constant-
velocity motion with no dead frames, so the recorded actions are smooth ramps.

The L1 target platform sits ~0.84-0.94 m from the fixed Franka base, beyond the arm's top-down
reach (~0.77 m with the gripper straight down). The caller therefore supplies a **tilted** place
orientation (gripper pitched toward the target) so the hand's length extends horizontal reach.
The machine is orientation-agnostic: it tracks whatever poses it is given.

State flow (tips 5-7 — pre-grasp above, grasp sequence, settle states):

    REST → APPROACH_ABOVE_OBJECT → APPROACH_OBJECT → GRASP_OBJECT
         → LIFT (straight up over the source, always reachable)
         → PLACE_OBJECT → RELEASE_OBJECT → RETREAT (terminal)

Each step the caller passes four poses: the current ``ee_pose``, the ``object_pose`` (grasp,
straight-down), a ``lift_pose`` (reachable waypoint above the source) and the ``place_pose``
(over the target, tilted). All poses are ``[x, y, z, qw, qx, qy, qz]`` in the robot-root frame.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

# State ids
REST = 0
APPROACH_ABOVE_OBJECT = 1
APPROACH_OBJECT = 2
GRASP_OBJECT = 3
LIFT = 4
PLACE_OBJECT = 5
PLACE_FLATTEN = 6
RELEASE_OBJECT = 7
LIFT_AWAY = 8
RETREAT = 9

STATE_NAMES = [
    "REST",
    "APPROACH_ABOVE_OBJECT",
    "APPROACH_OBJECT",
    "GRASP_OBJECT",
    "LIFT",
    "PLACE_OBJECT",
    "PLACE_FLATTEN",
    "RELEASE_OBJECT",
    "LIFT_AWAY",
    "RETREAT",
]

_GRIP_OPEN = 1.0
_GRIP_CLOSE = -1.0


class PickAndPlaceSm:
    """Velocity-limited task-space pick-and-place state machine (vectorized over envs).

    Args:
        dt: Environment step time (sim dt * decimation), in seconds.
        num_envs: Number of parallel environments.
        device: Torch device the env runs on.
        max_lin_speed: Cap on the commanded EE translation speed (m/s) — sets motion smoothness.
        max_ang_speed: Cap on the commanded EE rotation speed (rad/s).
        grasp_threshold: EE position tolerance (m) for arriving at the cube before grasping.
        place_threshold: EE position tolerance (m) for arriving at the place pose.
        above_offset: Height (m) of the pre-grasp "above object" waypoint.
        grasp_settle: Dwell (s) while the gripper closes on the cube.
        release_settle: Dwell (s) while the gripper opens to release.
        place_settle: Dwell (s) at the place pose before releasing.
        place_timeout: Max dwell (s) in PLACE before releasing anyway (edge-of-reach safety).
    """

    def __init__(
        self,
        dt: float,
        num_envs: int,
        device: torch.device | str = "cuda:0",
        max_lin_speed: float = 0.4,
        place_lin_speed: float = 0.12,
        max_ang_speed: float = 2.0,
        grasp_threshold: float = 0.01,
        place_threshold: float = 0.02,
        above_offset: float = 0.12,
        grasp_settle: float = 0.4,
        release_settle: float = 0.5,
        place_settle: float = 0.6,
        place_timeout: float = 4.0,
        place_slowdown_radius: float = 0.08,
        place_flatten_time: float = 0.9,
        backoff_height: float = 0.15,
    ):
        self.dt = float(dt)
        self.num_envs = num_envs
        self.device = device

        self.max_lin_step = max_lin_speed * self.dt
        self.place_lin_step = place_lin_speed * self.dt
        self.max_ang_step = max_ang_speed * self.dt
        self.grasp_threshold = grasp_threshold
        self.place_threshold = place_threshold
        self.above_offset = above_offset
        self.grasp_settle = grasp_settle
        self.release_settle = release_settle
        self.place_settle = place_settle
        self.place_timeout = place_timeout
        self.place_slowdown_radius = place_slowdown_radius
        self.place_flatten_time = place_flatten_time
        self.backoff_height = backoff_height
        # via-point arrival tolerance for the (lead) reference, not the actual arm
        self.arrival_eps = 0.005

        self.sm_state = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.wait_time = torch.zeros(num_envs, device=device)
        # persistent commanded reference [x,y,z, qw,qx,qy,qz]
        self.des_ee_pose = torch.zeros(num_envs, 7, device=device)
        self.des_ee_pose[:, 3] = 1.0
        self.des_gripper = torch.full((num_envs,), _GRIP_OPEN, device=device)

    def reset_idx(self, env_ids: Sequence[int] | None = None):
        """Reset the state machine for the given environments (defaults to all)."""
        if env_ids is None:
            env_ids = slice(None)
        self.sm_state[env_ids] = REST
        self.wait_time[env_ids] = 0.0

    def compute(
        self,
        ee_pose: torch.Tensor,
        object_pose: torch.Tensor,
        lift_pose: torch.Tensor,
        place_pose: torch.Tensor,
        place_flat_pose: torch.Tensor,
    ) -> torch.Tensor:
        """Advance the machine one step; return the 8-D action ``[x,y,z,qw,qx,qy,qz,grip]``.

        ``place_pose`` is the tilted set-down pose (reaches the far target); ``place_flat_pose``
        is the top-down, target-yaw pose used to lay the cube flat before release so it does not
        tip/rotate.
        """
        ee_pos, ee_quat = ee_pose[:, :3], ee_pose[:, 3:7]
        obj_pos, obj_quat = object_pose[:, :3], object_pose[:, 3:7]
        above_pos = obj_pos.clone()
        above_pos[:, 2] = above_pos[:, 2] + self.above_offset

        state = self.sm_state

        # ── select per-phase goal pose + gripper command ───────────────────────────────
        goal_pos = torch.zeros_like(ee_pos)
        goal_quat = ee_quat.clone()
        grip = torch.full((self.num_envs,), _GRIP_OPEN, device=self.device)

        def _set(mask, pos, quat, grip_val):
            goal_pos[mask] = pos[mask]
            goal_quat[mask] = quat[mask]
            grip[mask] = grip_val

        _set(state == REST, ee_pos, ee_quat, _GRIP_OPEN)
        _set(state == APPROACH_ABOVE_OBJECT, above_pos, obj_quat, _GRIP_OPEN)
        _set(state == APPROACH_OBJECT, obj_pos, obj_quat, _GRIP_OPEN)
        _set(state == GRASP_OBJECT, obj_pos, obj_quat, _GRIP_CLOSE)
        _set(state == LIFT, lift_pose[:, :3], lift_pose[:, 3:7], _GRIP_CLOSE)
        _set(state == PLACE_OBJECT, place_pose[:, :3], place_pose[:, 3:7], _GRIP_CLOSE)
        _set(state == PLACE_FLATTEN, place_flat_pose[:, :3], place_flat_pose[:, 3:7], _GRIP_CLOSE)
        _set(state == RELEASE_OBJECT, place_flat_pose[:, :3], place_flat_pose[:, 3:7], _GRIP_OPEN)
        # lift straight up off the placed cube before moving away, so the open gripper does not
        # sweep into it during the lateral retreat
        away_pos = place_flat_pose[:, :3].clone()
        away_pos[:, 2] = away_pos[:, 2] + self.backoff_height
        _set(state == LIFT_AWAY, away_pos, place_flat_pose[:, 3:7], _GRIP_OPEN)
        _set(state == RETREAT, lift_pose[:, :3], lift_pose[:, 3:7], _GRIP_OPEN)

        # seed the reference to the current EE pose while at REST
        rest_mask = state == REST
        self.des_ee_pose[rest_mask, :3] = ee_pos[rest_mask]
        self.des_ee_pose[rest_mask, 3:7] = ee_quat[rest_mask]

        # ── advance the reference toward the goal at capped linear/angular speed ─────────
        des_pos = self.des_ee_pose[:, :3]
        des_quat = self.des_ee_pose[:, 3:7]

        # advance the reference toward the goal at a capped step. During the *final* part of
        # the place (within place_slowdown_radius of the goal) move slowly so the cube contacts
        # the platform softly — avoiding the bounce/tumble a fast set-down causes. The rest of
        # the motion (incl. the transit to the place) stays at full speed.
        delta = goal_pos - des_pos
        dist = torch.linalg.norm(delta, dim=-1, keepdim=True)
        near_place = (state == PLACE_OBJECT).unsqueeze(-1) & (dist < self.place_slowdown_radius)
        gentle = near_place | (state == PLACE_FLATTEN).unsqueeze(-1)  # slow set-down and flatten
        lin_step = torch.where(gentle, self.place_lin_step, self.max_lin_step)
        stepped = des_pos + delta / dist.clamp_min(1e-9) * torch.minimum(dist, lin_step)
        self.des_ee_pose[:, :3] = stepped

        # shortest-arc capped nlerp toward goal orientation
        dot = (des_quat * goal_quat).sum(-1, keepdim=True)
        goal_q = torch.where(dot < 0.0, -goal_quat, goal_quat)
        ang = torch.arccos(dot.abs().clamp(max=1.0 - 1e-7))
        t = (self.max_ang_step / ang.clamp_min(1e-6)).clamp(max=1.0)
        new_quat = des_quat + t * (goal_q - des_quat)
        self.des_ee_pose[:, 3:7] = new_quat / torch.linalg.norm(new_quat, dim=-1, keepdim=True).clamp_min(1e-9)

        # ── transition logic ────────────────────────────────────────────────────────────
        ref_err = torch.linalg.norm(self.des_ee_pose[:, :3] - goal_pos, dim=-1)
        actual_err = torch.linalg.norm(ee_pos - goal_pos, dim=-1)
        self.wait_time = self.wait_time + self.dt
        w = self.wait_time

        advance = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        advance |= state == REST  # seeded; move on immediately
        # via-points: advance the instant the (lead) reference arrives — no slowdown
        via = (state == APPROACH_ABOVE_OBJECT) | (state == LIFT) | (state == LIFT_AWAY)
        advance |= via & (ref_err < self.arrival_eps)
        # grasp-critical: require the actual arm to reach the cube
        advance |= (state == APPROACH_OBJECT) & (actual_err < self.grasp_threshold)
        # gripper settles
        advance |= (state == GRASP_OBJECT) & (w >= self.grasp_settle)
        advance |= (state == RELEASE_OBJECT) & (w >= self.release_settle)
        # place: arm arrives + brief settle, or give up at the edge of reach
        advance |= (state == PLACE_OBJECT) & (
            ((actual_err < self.place_threshold) & (w >= self.place_settle)) | (w >= self.place_timeout)
        )
        # flatten: dwell while the gripper rotates the cube flat onto the platform
        advance |= (state == PLACE_FLATTEN) & (w >= self.place_flatten_time)
        # RETREAT is terminal

        can_advance = advance & (state < RETREAT)
        self.sm_state = torch.where(can_advance, state + 1, state)
        self.wait_time = torch.where(advance, torch.zeros_like(w), w)

        self.des_gripper = grip
        return torch.cat([self.des_ee_pose, self.des_gripper.unsqueeze(-1)], dim=-1)
