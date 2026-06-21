"""RL Level 2 — student environment config (randomised goal position + heading)."""

from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
import torch
from isaaclab.envs import ManagerBasedRLEnv

from final_project.tasks.manager_based.final_project.env.rl_eval_env import RLEvalEnvL2Cfg


@configclass
class ObservationsCfg:

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        # TODO: add observation terms (goal heading is now randomised — include it!)
        #! ============================
        goal_pose = ObsTerm(func=mdp.generated_commands, params={"command_name": "goal_pose"})
        actions = ObsTerm(func=mdp.last_action)
        #! ============================

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class ActionsCfg:
    wheel_velocities = mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=["joint_wheel_left", "joint_wheel_right"],
        scale=10.0,
    )

#! ============================
def goal_position_reward(env: ManagerBasedRLEnv, std: float = 1.0, command_name: str = "goal_pose") -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    pos_error = torch.norm(command[:, :2], dim=1)
    return torch.exp(-pos_error / std)


def goal_heading_reward(env: ManagerBasedRLEnv, std: float = 0.5, command_name: str = "goal_pose") -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    pos_error = torch.norm(command[:, :2], dim=1)
    heading_error = torch.atan2(command[:, 2], command[:, 3])
    # Scale heading reward by proximity to the goal (only active close to goal)
    proximity_scale = torch.exp(-pos_error / 1.0)
    return torch.exp(-heading_error.abs() / std) * proximity_scale
#! ============================

@configclass
class RewardsCfg:
    # TODO: add reward terms
    #! ============================
    # Tracking rewards
    goal_pos = RewTerm(
        func=goal_position_reward,
        weight=10.0,
        params={"std": 2.0, "command_name": "goal_pose"},
    )
    goal_pos_fine = RewTerm(
        func=goal_position_reward,
        weight=35.0,
        params={"std": 0.15, "command_name": "goal_pose"},
    )
    goal_heading = RewTerm(
        func=goal_heading_reward,
        weight=15.0,
        params={"std": 0.3, "command_name": "goal_pose"},
    )
    # Regularization
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    action_l2 = RewTerm(func=mdp.action_l2, weight=-0.001)
    #! ============================


# ── Optional extensions ───────────────────────────────────────────────────────
# Add sensors — subclass RLSceneCfg (has robot, ground, light):
# from final_project.tasks.manager_based.final_project.env.rl_eval_env import RLSceneCfg
# from isaaclab.sensors import ContactSensorCfg
# @configclass
# class CustomSceneCfg(RLSceneCfg):
#     contact_sensor = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", ...)

# Add termination conditions (time_out always present via RLTerminationsCfg):
# from isaaclab.managers import TerminationTermCfg as DoneTerm
# from final_project.tasks.manager_based.final_project.env.rl_eval_env import RLTerminationsCfg
# @configclass
# class CustomTerminationsCfg(RLTerminationsCfg):
#     goal_reached = DoneTerm(func=..., params={...})


@configclass
class EnvCfg(RLEvalEnvL2Cfg):
    """RL Level 2 — goal pos_x∈[-1,1], pos_y∈[3,4], heading∈[π/4, 3π/4]."""

    # scene: CustomSceneCfg = CustomSceneCfg(num_envs=64, env_spacing=15.0)
    # terminations: CustomTerminationsCfg = CustomTerminationsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
