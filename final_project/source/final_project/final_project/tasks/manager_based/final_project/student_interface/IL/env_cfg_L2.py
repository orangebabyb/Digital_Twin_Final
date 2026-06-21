"""IL Level 2 — student environment config (L1 + target platform yaw randomized)."""

from final_project.tasks.manager_based.final_project.env.il_eval_env import ILEvalEnvL2Cfg
from isaaclab.utils import configclass

from ._common import ActionsCfg, CustomSceneCfg, ObservationsCfg


@configclass
class EnvCfg(ILEvalEnvL2Cfg):
    """IL Level 2 — L1 + target platform yaw∈[-π/4, π/4]."""

    scene: CustomSceneCfg = CustomSceneCfg(num_envs=64, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
