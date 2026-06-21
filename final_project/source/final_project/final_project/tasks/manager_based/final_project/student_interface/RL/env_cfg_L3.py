"""RL Level 3 — student environment config (randomised goal + obstacle on straight-line path)."""

from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
import torch
from isaaclab.envs import ManagerBasedRLEnv

from final_project.tasks.manager_based.final_project.env.rl_eval_env import RLEvalEnvL3Cfg


@configclass
class ObservationsCfg:

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        # TODO: add observation terms — obstacle avoidance likely needs a proximity sensor
        #! ============================
        goal_pose = ObsTerm(func=mdp.generated_commands, params={"command_name": "goal_pose"})
        actions = ObsTerm(func=mdp.last_action)
        # Obstacle slots position relative to robot env origins
        obstacle_box_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("obstacle_box")})
        obstacle_klt_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("obstacle_klt")})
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
        weight=25.0,
        params={"std": 0.15, "command_name": "goal_pose"},
    )
    goal_heading = RewTerm(
        func=goal_heading_reward,
        weight=15.0,
        params={"std": 0.3, "command_name": "goal_pose"},
    )
    # Collision penalty
    collision_penalty = RewTerm(
        func=mdp.undesired_contacts,
        weight=-15.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor"), "threshold": 1.0},
    )
    # Regularization
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    action_l2 = RewTerm(func=mdp.action_l2, weight=-0.001)
    #! ============================


# ── Optional extensions ───────────────────────────────────────────────────────
# Add sensors — subclass RLSceneL3Cfg (keeps obstacle_box + obstacle_klt slots):
# from final_project.tasks.manager_based.final_project.env.rl_eval_env import RLSceneL3Cfg
# from isaaclab.sensors import ContactSensorCfg
# @configclass
# class CustomSceneCfg(RLSceneL3Cfg):
#     contact_sensor = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", ...)
#! ============================
from final_project.tasks.manager_based.final_project.env.rl_eval_env import RLSceneL3Cfg
from isaaclab.sensors import ContactSensorCfg


@configclass
class CustomSceneCfg(RLSceneL3Cfg):
    contact_sensor = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        update_period=0.0,
        history_length=3,
        track_pose=False,
    )
#! ============================

# Add termination conditions (time_out always present via RLTerminationsCfg):
# from isaaclab.managers import TerminationTermCfg as DoneTerm
# from final_project.tasks.manager_based.final_project.env.rl_eval_env import RLTerminationsCfg
# @configclass
# class CustomTerminationsCfg(RLTerminationsCfg):
#     collision = DoneTerm(func=..., params={...})
#! ============================
from isaaclab.managers import TerminationTermCfg as DoneTerm
from final_project.tasks.manager_based.final_project.env.rl_eval_env import RLTerminationsCfg


@configclass
class CustomTerminationsCfg(RLTerminationsCfg):
    collision = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor"), "threshold": 1.0},
    )
#! ============================


@configclass
class EnvCfg(RLEvalEnvL3Cfg):
    """RL Level 3 — L2 + one USD obstacle placed on the robot's straight-line path."""

    # scene: CustomSceneCfg = CustomSceneCfg(num_envs=64, env_spacing=15.0)
    # terminations: CustomTerminationsCfg = CustomTerminationsCfg()
    #! ============================
    scene: CustomSceneCfg = CustomSceneCfg(num_envs=64, env_spacing=15.0)
    terminations: CustomTerminationsCfg = CustomTerminationsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()

    def __post_init__(self) -> None:
        self.scene.robot.spawn.activate_contact_sensors = True
        super().__post_init__()
    #! ============================
