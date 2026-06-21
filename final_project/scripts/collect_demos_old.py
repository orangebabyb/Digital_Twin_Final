# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to collect demonstrations for Franka Pick and Place task using a heuristic state machine."""

import argparse

from isaaclab.app import AppLauncher

# Create parser for CLI arguments
parser = argparse.ArgumentParser(description="Collect demonstrations using a heuristic state machine.")
parser.add_argument("--num_envs", type=int, default=64, help="Number of environments to simulate.")
parser.add_argument("--num_episodes", type=int, default=50, help="Number of successful episodes to collect.")
parser.add_argument("--task", type=str, default="FinalProject-IL-L3-v0", help="Name of the task.")
parser.add_argument("--record", action="store_true", default=False, help="Record and save successful episodes to HDF5.")
parser.add_argument("--output", type=str, default="datasets/franka_l3_demos.hdf5", help="Path to save the HDF5 dataset.")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch
import os
import numpy as np

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import final_project.tasks  # noqa: F401
from isaaclab.controllers.differential_ik import DifferentialIKController
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.utils.math import euler_xyz_from_quat, quat_mul, wrap_to_pi, yaw_quat
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler


#! ============================
from pick_place_sm import PickAndPlaceSm
from expert_targets import compute_targets
#! ============================


def _get_action_slices(action_manager):
    """Return action tensor slices for the named action terms."""
    term_names = list(getattr(action_manager, "active_terms", []))
    if not term_names and hasattr(action_manager, "_terms"):
        term_names = list(action_manager._terms.keys())

    if "arm" not in term_names or "gripper" not in term_names:
        raise RuntimeError(f"Expected action terms 'arm' and 'gripper', got: {term_names}")

    slices = {}
    start = 0
    for name in term_names:
        if hasattr(action_manager, "get_term"):
            term = action_manager.get_term(name)
        else:
            term = action_manager._terms[name]

        dim = getattr(term, "action_dim", None)
        if dim is None:
            dim = getattr(term, "_action_dim", None)
        if dim is None:
            raw_actions = getattr(term, "raw_actions", None)
            if raw_actions is not None:
                dim = raw_actions.shape[-1]
        if dim is None:
            raise RuntimeError(f"Could not resolve action dimension for action term '{name}'.")

        end = start + int(dim)
        slices[name] = slice(start, end)
        start = end

    return slices




def main():
    print(f"[INFO] Launching environment: {args_cli.task}")
    
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    # Ensure concatenate_terms is False so we get individual dictionary keys for observations
    env_cfg.observations.policy.concatenate_terms = False
    env_cfg.actions.arm.scale = 4.0

    # create environment
    env = gym.make(args_cli.task, cfg=env_cfg)
    device = env.unwrapped.device

    unwrapped_env = env.unwrapped
    robot = unwrapped_env.scene["robot"]
    cube = unwrapped_env.scene["cube"]
    target_platform = unwrapped_env.scene["target_platform"]
    action_slices = _get_action_slices(unwrapped_env.action_manager)
    action_dim = max(action_slice.stop for action_slice in action_slices.values())
    print(f"[INFO] Action slices: arm={action_slices['arm']}, gripper={action_slices['gripper']}")

    # Set up Differential IK Controller
    ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    ik_controller = DifferentialIKController(ik_cfg, args_cli.num_envs, device)

    # Resolve body index for panda_hand
    ee_idx = robot.find_bodies("panda_hand")[0][0]
    jacobian_ee_idx = ee_idx - 1  # base link has no Jacobian in PhysX view
    # nthu's ee_frame uses panda_hand + 0.1034m z offset (fingertip level)
    # We must apply same offset so SM targets match actual fingertip position
    FINGER_OFFSET = 0.1034

    # Set up recorders if required
    collected_count = 0
    count_total = 0
    count_pos = 0
    count_yaw = 0
    count_both = 0

    if args_cli.record:
        output_dir = os.path.dirname(args_cli.output)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        file_handler = HDF5DatasetFileHandler()
        file_handler.create(args_cli.output, args_cli.task)
        print(f"[INFO] Recording dataset to: {args_cli.output}")
    else:
        file_handler = None

    # Reset environment
    obs, info = env.reset()

    # Initialize state machine
    grasp_quat = torch.zeros((args_cli.num_envs, 4), device=device)
    grasp_quat[:, 1] = 1.0  # top-down (w=0, x=1, y=0, z=0)
    z_axis = torch.tensor([0.0, 0.0, 1.0], device=device).expand(args_cli.num_envs, 3)
    max_tilt = torch.deg2rad(torch.tensor(55.0, device=device))

    sm = PickAndPlaceSm(
        dt=env_cfg.sim.dt * env_cfg.decimation,
        num_envs=args_cli.num_envs,
        device=device,
        max_lin_speed=0.4,
        place_lin_speed=0.12,
        max_ang_speed=2.0,
        above_offset=0.12,
    )
    
    # Episode accumulation buffers
    episode_buffers = [EpisodeData() for _ in range(args_cli.num_envs)]
    obs_keys = ["joint_pos", "joint_vel", "cube_pos", "cube_quat", "source_platform_pos", "source_platform_quat", "target_platform_pos", "target_platform_quat"]

    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # Get current observation elements
            obs_dict = obs["policy"]
            
            ee_pos_w = robot.data.body_pos_w[:, ee_idx]
            ee_quat_w = robot.data.body_quat_w[:, ee_idx]

            # Compute fingertip position in world frame (panda_hand + 0.1034m along EE z-axis)
            # nthu's SM is designed to target this fingertip position
            # panda_hand z-axis in world frame (3rd column of rotation matrix from quat)
            # quat is [w, x, y, z]; z-axis of frame = 2*(xz+wy, yz-wx, 0.5-x^2-y^2) roughly
            qw, qx, qy, qz = ee_quat_w[:,0], ee_quat_w[:,1], ee_quat_w[:,2], ee_quat_w[:,3]
            zaxis_x = 2*(qx*qz + qw*qy)
            zaxis_y = 2*(qy*qz - qw*qx)
            zaxis_z = 1 - 2*(qx*qx + qy*qy)
            zaxis = torch.stack([zaxis_x, zaxis_y, zaxis_z], dim=-1)  # (N, 3)
            fingertip_pos_w = ee_pos_w + FINGER_OFFSET * zaxis

            # Current EE pose relative to env origin (fingertip frame, matching nthu's ee_frame)
            ee_pose = torch.cat([
                fingertip_pos_w - unwrapped_env.scene.env_origins,
                ee_quat_w
            ], dim=-1)

            # Compute expert targets
            tgt = compute_targets(
                unwrapped_env.scene,
                unwrapped_env.scene.env_origins,
                grasp_quat,
                z_axis,
                max_tilt,
                flatten_factor=0.4,
                lift_clearance=0.30,
            )
            # Add a small Z-offset (1.5 cm) to the place targets to prevent the arm from 
            # pushing the cube into the collision mesh of the target platform, causing physics jitter.
            tgt["place_pose"][:, 2] += 0.015
            tgt["place_flat_pose"][:, 2] += 0.015

            # Advance SM
            sm_action = sm.compute(
                ee_pose, tgt["object_pose"], tgt["lift_pose"], tgt["place_pose"], tgt["place_flat_pose"]
            )
            
            # The sm_action is [x, y, z, qw, qx, qy, qz, gripper] in fingertip frame relative to origin
            # IK needs panda_hand target (subtract finger offset along z-axis)
            fingertip_target_pos = sm_action[:, :3] + unwrapped_env.scene.env_origins
            target_quat = sm_action[:, 3:7]
            target_gripper = sm_action[:, 7:8]
            # Convert fingertip target → panda_hand target (subtract offset along EE z-axis)
            qw2, qx2, qy2, qz2 = target_quat[:,0], target_quat[:,1], target_quat[:,2], target_quat[:,3]
            tgt_zaxis_x = 2*(qx2*qz2 + qw2*qy2)
            tgt_zaxis_y = 2*(qy2*qz2 - qw2*qx2)
            tgt_zaxis_z = 1 - 2*(qx2*qx2 + qy2*qy2)
            tgt_zaxis = torch.stack([tgt_zaxis_x, tgt_zaxis_y, tgt_zaxis_z], dim=-1)
            target_pos = fingertip_target_pos - FINGER_OFFSET * tgt_zaxis  # panda_hand world pos

            # Compute joint space targets using Differential IK
            # Get geometric Jacobian
            jacobians = robot.root_physx_view.get_jacobians()
            jacobian_arm = jacobians[:, jacobian_ee_idx, :, 0:7]

            ik_controller.set_command(
                torch.cat([target_pos, target_quat], dim=-1),
                ee_pos_w,
                ee_quat_w
            )
            current_joint_pos = robot.data.joint_pos[:, 0:7]
            des_joint_pos = ik_controller.compute(ee_pos_w, ee_quat_w, jacobian_arm, current_joint_pos)

            # Scale actions to expected [-1.0, 1.0] range
            #! ============================
            action_arm = (des_joint_pos - robot.data.default_joint_pos[:, 0:7]) / env_cfg.actions.arm.scale
            #! ============================
            # Do not clamp action_arm to [-1.0, 1.0] because if the robot needs to stretch, 
            # clamping it will distort the IK trajectory and cause shaking/fighting.
            action_gripper = torch.clamp(target_gripper, -1.0, 1.0)

            actions = torch.zeros((args_cli.num_envs, action_dim), device=device)
            actions[:, action_slices["arm"]] = action_arm
            actions[:, action_slices["gripper"]] = action_gripper

            # Accumulate step in buffers before env.step (to record state-action pairs)
            if args_cli.record:
                for i in range(args_cli.num_envs):
                    # Add current observation
                    for k in obs_keys:
                        episode_buffers[i].add(f"obs/{k}", obs_dict[k][i])
                    # Add action applied to this observation
                    episode_buffers[i].add("actions", actions[i])

            # Apply actions
            obs, reward, terminated, truncated, info = env.step(actions)
            dones = terminated | truncated

            # Accumulate reward and done status after env.step
            if args_cli.record:
                for i in range(args_cli.num_envs):
                    episode_buffers[i].add("rewards", torch.tensor(reward[i], device=device))
                    episode_buffers[i].add("dones", torch.tensor(dones[i], device=device))

            # Handle resets and success checking
            dones_idx = dones.nonzero().squeeze(-1)
            if len(dones_idx) > 0:
                batch_total = len(dones_idx)
                batch_pos = 0
                batch_yaw = 0
                batch_both = 0

                for i in dones_idx.tolist():
                    # Check if the episode was successful
                    cube_p = obs_dict["cube_pos"][i]
                    target_p = obs_dict["target_platform_pos"][i]
                    cube_q = obs_dict["cube_quat"][i]
                    target_q = obs_dict["target_platform_quat"][i]

                    # Metric error check
                    error_xy = torch.norm(cube_p[:2] - target_p[:2])
                    error_z = torch.abs(cube_p[2] - (target_p[2] + 0.05))
                    
                    _, _, cube_yaw = euler_xyz_from_quat(cube_q.unsqueeze(0))
                    _, _, plat_yaw = euler_xyz_from_quat(target_q.unsqueeze(0))
                    error_yaw = torch.abs(wrap_to_pi(cube_yaw[0] - plat_yaw[0]))

                    success_pos = bool(error_xy < 0.05)
                    success_yaw = bool(error_yaw < 0.2618)
                    success = success_pos and success_yaw

                    count_total += 1
                    if success_pos: count_pos += 1
                    if success_yaw: count_yaw += 1
                    if success: count_both += 1

                    if success_pos: batch_pos += 1
                    if success_yaw: batch_yaw += 1
                    if success: batch_both += 1

                    if success and args_cli.record:
                        episode_buffers[i].pre_export()
                        episode_buffers[i].success = True
                        file_handler.write_episode(episode_buffers[i])
                        collected_count += 1
                    elif args_cli.record and args_cli.num_envs <= 2:
                        print(f"[WARN] Episode ended in Env {i} but failed: error_xy={error_xy:.4f}, error_z={error_z:.4f}, error_yaw={error_yaw:.4f}")

                    # Reset episode buffer & state machine for this environment
                    episode_buffers[i] = EpisodeData()
                    sm.reset_idx(torch.tensor([i], device=device))

                if not args_cli.record:
                    print(f"\n[INFO] BATCH COMPLETED ({batch_total} episodes) | Progress: {count_total}/{args_cli.num_episodes}")
                    print(f"       Position < 5cm : {batch_pos} ({(batch_pos/batch_total)*100:.1f}%)")
                    print(f"       Yaw < 15°      : {batch_yaw} ({(batch_yaw/batch_total)*100:.1f}%)")
                    print(f"       Both (Success) : {batch_both} ({(batch_both/batch_total)*100:.1f}%)")
                else:
                    print(f"\n[INFO] BATCH COMPLETED ({batch_total} episodes) | Demos collected: {collected_count}/{args_cli.num_episodes}")
                    print(f"       Position < 5cm : {batch_pos} ({(batch_pos/batch_total)*100:.1f}%)")
                    print(f"       Yaw < 15°      : {batch_yaw} ({(batch_yaw/batch_total)*100:.1f}%)")
                    print(f"       Both (Success) : {batch_both} ({(batch_both/batch_total)*100:.1f}%)")

                # Check if termination target reached
                if args_cli.record and collected_count >= args_cli.num_episodes:
                    break
                elif not args_cli.record and count_total >= args_cli.num_episodes:
                    break

    # Cleanup
    print("\n" + "="*50)
    print(f"EVALUATION SUMMARY")
    print("="*50)
    print(f"Total Episodes: {count_total}")
    if count_total > 0:
        print(f"Position < 5cm : {count_pos} ({count_pos/count_total*100:.1f}%)")
        print(f"Yaw < 15°      : {count_yaw} ({count_yaw/count_total*100:.1f}%)")
        print(f"Both (Success) : {count_both} ({count_both/count_total*100:.1f}%)")
    print("="*50 + "\n")

    if file_handler is not None:
        file_handler.flush()
        file_handler.close()
        print(f"[INFO] HDF5 file closed. Total collected successful demonstrations: {collected_count}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
