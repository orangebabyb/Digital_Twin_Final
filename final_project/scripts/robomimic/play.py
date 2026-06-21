# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play and evaluate a trained policy from robomimic.

This script loads a robomimic policy and plays it in an Isaac Lab environment.
"""

import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Evaluate robomimic policy for Isaac Lab environment.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Pytorch model checkpoint to load.")
parser.add_argument("--horizon", type=int, default=800, help="Step horizon of each rollout.")
parser.add_argument("--num_rollouts", type=int, default=50, help="Number of rollouts (episodes) to evaluate.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel environments to run.")
parser.add_argument("--seed", type=int, default=101, help="Random seed.")
parser.add_argument(
    "--ddim",
    action="store_true",
    default=False,
    help="Sample with a DDIM scheduler at eval instead of the trained DDPM (faster, fewer denoising steps).",
)
parser.add_argument(
    "--ddim_steps",
    type=int,
    default=10,
    help="Number of DDIM denoising steps when --ddim is set (default: 10).",
)
parser.add_argument(
    "--norm_factor_min", type=float, default=None, help="Optional: minimum value of the normalization factor."
)
parser.add_argument(
    "--norm_factor_max", type=float, default=None, help="Optional: maximum value of the normalization factor."
)
parser.add_argument("--enable_pinocchio", default=False, action="store_true", help="Enable Pinocchio.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_dir", type=str, default="C:/Users/Orangebaby/Desktop/DT_Final/record", help="Directory to save videos.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

if args_cli.enable_pinocchio:
    import pinocchio  # noqa: F401

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import collections
import random
import math
import final_project.tasks  # noqa: F401
import gymnasium as gym
import numpy as np
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.tensor_utils as TensorUtils
import torch
from isaaclab_tasks.utils import parse_env_cfg
from final_project.tasks.manager_based.final_project.student_interface.IL.mdp.terminations import _yaw


def main():
    """Run a trained policy from robomimic with Isaac Lab environment."""
    # parse configuration
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric)

    # Set observations to dictionary mode for Robomimic
    env_cfg.observations.policy.concatenate_terms = False

    # Set termination conditions (we handle timeout ourselves)
    env_cfg.terminations.time_out = None

    # Disable recorder
    env_cfg.recorders = None

    # Create environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None).unwrapped

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": args_cli.video_dir,
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
            "name_prefix": args_cli.task,
        }
        print(f"[INFO] Recording videos to folder: {args_cli.video_dir}")
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # Set seed
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    random.seed(args_cli.seed)
    env.unwrapped.seed(args_cli.seed)

    # Acquire device
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)

    # Load the policy
    policy, _ = FileUtils.policy_from_checkpoint(ckpt_path=args_cli.checkpoint, device=device)

    # Optionally swap the trained DDPM sampler for DDIM at eval time
    if args_cli.ddim:
        from diffusers.schedulers.scheduling_ddim import DDIMScheduler
        algo = policy.policy
        ddim_cfg = algo.algo_config.ddim
        with algo.algo_config.values_unlocked():
            algo.algo_config.ddpm.enabled = False
            algo.algo_config.ddim.enabled = True
            algo.algo_config.ddim.num_inference_timesteps = args_cli.ddim_steps
        algo.noise_scheduler = DDIMScheduler(
            num_train_timesteps=ddim_cfg.num_train_timesteps,
            beta_schedule=ddim_cfg.beta_schedule,
            clip_sample=ddim_cfg.clip_sample,
            set_alpha_to_one=ddim_cfg.set_alpha_to_one,
            steps_offset=ddim_cfg.steps_offset,
            prediction_type=ddim_cfg.prediction_type,
        )
        print(f"[INFO] Eval sampler: DDIM with {args_cli.ddim_steps} denoising steps")
    else:
        print("[INFO] Eval sampler: DDPM (trained schedule)")

    # Retrieve observation horizon
    try:
        obs_horizon = int(policy.policy.algo_config.horizon.observation_horizon)
    except (AttributeError, KeyError, RuntimeError):
        obs_horizon = 1

    num_envs = args_cli.num_envs
    total_rollouts = args_cli.num_rollouts
    rollouts_completed = 0

    # Metrics storage
    pos_success_list = []
    yaw_success_list = []
    both_success_list = []

    print(f"\n[INFO] Starting evaluation: total_rollouts={total_rollouts}, parallel_envs={num_envs}\n")

    # Run rollouts in batches of size num_envs
    while rollouts_completed < total_rollouts:
        # Reset environment
        obs_dict, _ = env.reset()
        policy.start_episode()
        
        # Prepare observation history buffer for each parallel environment
        obs_history = collections.deque(maxlen=obs_horizon)
        action_queues = [collections.deque() for _ in range(num_envs)]
        
        # Track final metrics per env for this batch of rollouts
        batch_pos_err = [None] * num_envs
        batch_yaw_err = [None] * num_envs

        for step in range(args_cli.horizon):
            # Extract observation frame for all envs
            frame = {k: obs_dict["policy"][k] for k in obs_dict["policy"]}

            obs_history.append(frame)
            while len(obs_history) < obs_horizon:
                obs_history.appendleft(frame)

            if obs_horizon > 1:
                # stack observations along the sequence dimension: shape [num_envs, obs_horizon, D]
                obs = {k: torch.stack([f[k] for f in obs_history], dim=1) for k in frame}
            else:
                # shape [num_envs, D]
                obs = frame

            # Compute actions
            is_diffusion = hasattr(policy.policy, "_get_action_trajectory")
            if is_diffusion:
                if len(action_queues[0]) == 0:
                    ob_tensor = policy._prepare_observation(obs, batched_ob=True)
                    action_trajectory = policy.policy._get_action_trajectory(obs_dict=ob_tensor)
                    action_trajectory = TensorUtils.to_numpy(action_trajectory)
                    for e_idx in range(num_envs):
                        action_queues[e_idx].extend(action_trajectory[e_idx])
                actions = np.stack([action_queues[e_idx].popleft() for e_idx in range(num_envs)], axis=0)
            else:
                actions = policy(obs, batched_ob=True)

            # Unnormalize actions if requested
            if args_cli.norm_factor_min is not None and args_cli.norm_factor_max is not None:
                actions = (
                    (actions + 1) * (args_cli.norm_factor_max - args_cli.norm_factor_min)
                ) / 2 + args_cli.norm_factor_min

            actions_tensor = torch.from_numpy(actions).to(device=device)

            # Step the environment
            obs_dict, _, terminated, truncated, _ = env.step(actions_tensor)

            # Calculate errors at each step to see if target was met
            cube = env.unwrapped.scene["cube"]
            target = env.unwrapped.scene["target_platform"]
            
            # Root positions
            cube_pos = cube.data.root_pos_w
            target_pos = target.data.root_pos_w

            # 1. Position error (XY distance in meters)
            xy_err = torch.linalg.norm(cube_pos[:, :2] - target_pos[:, :2], dim=-1)
            
            # 2. Orientation error (Yaw error wrapped to 90 degrees)
            yaw_diff = _yaw(cube.data.root_quat_w) - _yaw(target.data.root_quat_w)
            yaw_err = torch.remainder(yaw_diff + math.pi / 4, math.pi / 2) - math.pi / 4
            yaw_err_deg = torch.abs(torch.rad2deg(yaw_err))

            # Store the current error metrics for output
            for e_idx in range(num_envs):
                batch_pos_err[e_idx] = xy_err[e_idx].item()
                batch_yaw_err[e_idx] = yaw_err_deg[e_idx].item()

            # Optional: Check if terminated or truncated
            if step == args_cli.horizon - 1 or (terminated.all() or truncated.all()):
                break

        # Process and output results for the completed rollouts in this batch
        batch_pos_success = []
        batch_yaw_success = []
        batch_both_success = []
        envs_in_batch = 0
        for e_idx in range(num_envs):
            if rollouts_completed >= total_rollouts:
                break
            rollout_id = rollouts_completed + 1
            final_xy = batch_pos_err[e_idx]
            final_yaw = batch_yaw_err[e_idx]

            # Criteria checks
            pass_pos = final_xy < 0.05
            pass_yaw = final_yaw < 15.0
            pass_both = pass_pos and pass_yaw

            pos_success_list.append(pass_pos)
            yaw_success_list.append(pass_yaw)
            both_success_list.append(pass_both)

            batch_pos_success.append(pass_pos)
            batch_yaw_success.append(pass_yaw)
            batch_both_success.append(pass_both)

            rollouts_completed += 1
            envs_in_batch += 1

        if envs_in_batch > 0:
            group_idx = (rollouts_completed - 1) // num_envs + 1
            pos_pct = sum(batch_pos_success) / envs_in_batch * 100
            yaw_pct = sum(batch_yaw_success) / envs_in_batch * 100
            both_pct = sum(batch_both_success) / envs_in_batch * 100
            print(f"Group {group_idx:02d} ({envs_in_batch} envs): "
                  f"Pos Success (<5cm): {pos_pct:.1f}%, "
                  f"Yaw Success (<15°): {yaw_pct:.1f}%, "
                  f"Both Success: {both_pct:.1f}%")

    # Final Summary
    total = len(both_success_list)
    pos_success_count = pos_success_list.count(True)
    yaw_success_count = yaw_success_list.count(True)
    both_success_count = both_success_list.count(True)

    print("\n" + "="*50)
    print("                EVALUATION SUMMARY")
    print("="*50)
    print(f"Total Rollouts Run: {total}")
    print(f"Position Success (< 5cm):  {pos_success_count}/{total} ({pos_success_count/total*100:.1f}%)")
    print(f"Orientation Success (< 15°): {yaw_success_count}/{total} ({yaw_success_count/total*100:.1f}%)")
    print(f"Overall Success (Both):     {both_success_count}/{total} ({both_success_count/total*100:.1f}%)")
    print("="*50 + "\n")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
