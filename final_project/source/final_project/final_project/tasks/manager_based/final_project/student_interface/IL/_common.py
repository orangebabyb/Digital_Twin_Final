"""Shared scene / action / observation / termination config for the IL levels (L1/L2/L3).

The scripted expert and the trained BC policy both use a task-space action (absolute IK
end-effector pose) plus a binary gripper, need an end-effector frame sensor, and share the same
observation set. These are identical across all three levels, so they live here and each
``env_cfg_L*.py`` imports them. Per-level differences (randomization, yaw requirement) are wired
in the individual level files.
"""

from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass

from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip

from final_project.tasks.manager_based.final_project.env.il_eval_env import ILSceneCfg

from . import mdp as student_mdp


@configclass
class CustomSceneCfg(ILSceneCfg):
    """ILSceneCfg + an end-effector frame transformer.

    ``ee_frame`` reports the world pose of the Franka TCP (panda_hand + tool offset). The
    scripted expert reads it to close the IK loop, and it is available for observations.
    """

    ee_frame: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
        debug_vis=False,
        visualizer_cfg=FRAME_MARKER_CFG.replace(prim_path="/Visuals/FrameTransformer"),
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/panda_hand",
                name="end_effector",
                offset=OffsetCfg(pos=(0.0, 0.0, 0.1034)),
            ),
        ],
    )


@configclass
class ActionsCfg:
    """Task-space control: action = absolute TCP pose [x, y, z, qw, qx, qy, qz] + gripper.

    Uses the high-PD Franka (FRANKA_PANDA_HIGH_PD_CFG in ILSceneCfg) for stiff IK tracking.
    """

    arm = mdp.DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="panda_hand",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
        body_offset=mdp.DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=(0.0, 0.0, 0.107)),
    )
    gripper = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_finger.*"],
        open_command_expr={"panda_finger_.*": 0.04},
        close_command_expr={"panda_finger_.*": 0.0},
    )


@configclass
class ObservationsCfg:
    """Policy observations for BC. Term names match the keys in ``agents/robomimic/bc.json``."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        object_position = ObsTerm(func=student_mdp.object_position_in_robot_root_frame)
        target_object_position = ObsTerm(func=student_mdp.target_position_in_robot_root_frame)
        target_object_orientation = ObsTerm(func=student_mdp.target_orientation_cos_sin)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
