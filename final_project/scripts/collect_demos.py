# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect imitation-learning demonstrations with the scripted pick-and-place expert.

Runs many environments in parallel, drives them with :class:`PickAndPlaceSm`, and records every
episode with Isaac Lab's recorder. A ``success`` termination (cube placed on target within
tolerance) is added at runtime so the recorder auto-marks and exports only successful episodes
to a robomimic HDF5 dataset — failed/edge-of-reach attempts are dropped.

Example:

    OMNI_KIT_ACCEPT_EULA=YES uv run python scripts/imitation_learning/collect_demos.py \
        --task FinalProject-IL-L1-v0 --num_envs 64 --num_demos 200 \
        --dataset_file ./datasets/il_l1.hdf5 --headless
"""

"""Launch Isaac Sim first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect IL demos with the scripted pick-and-place expert.")
parser.add_argument("--task", type=str, default="FinalProject-IL-L1-v0", help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=64, help="Number of parallel environments.")
parser.add_argument("--num_demos", type=int, default=200, help="Number of successful demos to collect.")
parser.add_argument("--dataset_file", type=str, default="./datasets/il_demos.hdf5", help="Output HDF5 path.")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric / use USD I/O.")
# expert knobs (mirror play_expert.py)
parser.add_argument("--max_tilt_deg", type=float, default=55.0, help="Max place tilt toward the target (deg).")
parser.add_argument("--flatten_factor", type=float, default=0.4, help="Fraction of place tilt kept when flattening.")
parser.add_argument("--lift_clearance", type=float, default=0.30, help="Lift height above the taller platform (m).")
parser.add_argument("--above_offset", type=float, default=0.12, help="Pre-grasp 'above object' height (m).")
parser.add_argument("--lin_speed", type=float, default=0.4, help="Cap on commanded EE translation speed (m/s).")
parser.add_argument("--place_speed", type=float, default=0.12, help="Slow EE speed (m/s) during the place set-down.")
parser.add_argument("--ang_speed", type=float, default=2.0, help="Cap on commanded EE rotation speed (rad/s).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything else."""

import json
import os

import final_project.tasks  # noqa: F401  (registers FinalProject-* gym envs)
import gymnasium as gym
import h5py
import numpy as np
import torch
from expert_targets import compute_targets
from final_project.tasks.manager_based.final_project.student_interface.IL.mdp import cube_placed_on_target
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from pick_place_sm import PickAndPlaceSm


def add_train_val_split(path: str, val_ratio: float = 0.1, seed: int = 0) -> None:
    """Add robomimic ``mask/train`` and ``mask/valid`` filter keys to the dataset.

    robomimic's BC config (bc.json) validates against a ``valid`` split, so the recorded HDF5
    needs these masks before training.
    """
    with h5py.File(path, "a") as f:
        demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
        rng = np.random.default_rng(seed)
        rng.shuffle(demos)
        n_val = max(1, int(round(val_ratio * len(demos)))) if len(demos) > 1 else 0
        valid, train = demos[:n_val], demos[n_val:]
        if "mask" in f:
            del f["mask"]
        grp = f.create_group("mask")
        grp.create_dataset("train", data=np.array([d.encode() for d in train]))
        grp.create_dataset("valid", data=np.array([d.encode() for d in valid]))
    print(f"[collect] split: {len(train)} train / {len(valid)} valid")


def fix_env_args(path: str, task: str) -> None:
    """Ensure the dataset's ``env_args`` has the keys robomimic >=0.5 expects.

    The recorder writes ``env_args`` without ``env_name``/``env_kwargs``; robomimic 0.5.0's
    ``get_env_metadata_from_dataset`` requires both (rollout is disabled, so contents are
    unused — they just need to exist).
    """
    with h5py.File(path, "a") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        env_args["env_name"] = task
        env_args.setdefault("type", 2)
        env_args["env_kwargs"] = {}
        f["data"].attrs["env_args"] = json.dumps(env_args)


def main():
    out_dir = os.path.dirname(args_cli.dataset_file) or "."
    out_name = os.path.splitext(os.path.basename(args_cli.dataset_file))[0]
    os.makedirs(out_dir, exist_ok=True)

    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )

    # robomimic wants per-key observations, not a single concatenated vector
    env_cfg.observations.policy.concatenate_terms = False

    # add a success termination so the recorder auto-exports only successful episodes.
    # L1 has no orientation requirement; L2/L3 require yaw too.
    require_yaw = "IL-L1" not in args_cli.task
    env_cfg.terminations.success = DoneTerm(func=cube_placed_on_target, params={"require_yaw": require_yaw})

    # record actions + states + observations; export successes only
    env_cfg.recorders = ActionStateRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = out_dir
    env_cfg.recorders.dataset_filename = out_name
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()

    device = env.device
    num_envs = env.num_envs

    grasp_quat = torch.zeros((num_envs, 4), device=device)
    grasp_quat[:, 1] = 1.0  # top-down (w=0, x=1, y=0, z=0)
    z_axis = torch.tensor([0.0, 0.0, 1.0], device=device).expand(num_envs, 3)
    max_tilt = torch.deg2rad(torch.tensor(args_cli.max_tilt_deg, device=device))

    actions = torch.zeros((num_envs, 8), device=device)
    actions[:, 3] = 1.0  # quat w
    actions[:, 7] = 1.0  # gripper open

    sm = PickAndPlaceSm(
        dt=env_cfg.sim.dt * env_cfg.decimation,
        num_envs=num_envs,
        device=device,
        max_lin_speed=args_cli.lin_speed,
        place_lin_speed=args_cli.place_speed,
        max_ang_speed=args_cli.ang_speed,
        above_offset=args_cli.above_offset,
    )

    print(
        f"[collect] task={args_cli.task} num_envs={num_envs} target={args_cli.num_demos} demos -> {args_cli.dataset_file}"
    )
    last_count = 0
    with torch.inference_mode():
        while simulation_app.is_running():
            dones = env.step(actions)[-2]
            tgt = compute_targets(
                env.scene,
                env.scene.env_origins,
                grasp_quat,
                z_axis,
                max_tilt,
                args_cli.flatten_factor,
                args_cli.lift_clearance,
            )
            ee_frame = env.scene["ee_frame"]
            ee_pose = torch.cat(
                [ee_frame.data.target_pos_w[:, 0, :] - env.scene.env_origins, ee_frame.data.target_quat_w[:, 0, :]],
                dim=-1,
            )
            actions = sm.compute(
                ee_pose, tgt["object_pose"], tgt["lift_pose"], tgt["place_pose"], tgt["place_flat_pose"]
            )

            if dones.any():
                sm.reset_idx(dones.nonzero(as_tuple=False).squeeze(-1))

            count = env.recorder_manager.exported_successful_episode_count
            if count != last_count:
                print(f"[collect] {count}/{args_cli.num_demos} successful demos", flush=True)
                last_count = count
            if count >= args_cli.num_demos:
                break

    env.close()
    if last_count > 0:
        add_train_val_split(args_cli.dataset_file)
        fix_env_args(args_cli.dataset_file, args_cli.task)
    print(f"[collect] done — {last_count} demos written to {args_cli.dataset_file}")


if __name__ == "__main__":
    main()
    simulation_app.close()
