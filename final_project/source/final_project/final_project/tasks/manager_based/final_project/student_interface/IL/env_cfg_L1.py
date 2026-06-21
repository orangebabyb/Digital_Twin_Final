"""IL Level 1 — student environment config (fixed platform orientation/height)."""

from final_project.tasks.manager_based.final_project.env.il_eval_env import ILEvalEnvL1Cfg
from isaaclab.utils import configclass

from ._common import ActionsCfg, CustomSceneCfg, ObservationsCfg


@configclass
class EnvCfg(ILEvalEnvL1Cfg):
    """IL Level 1 — randomized cube/source x/y and target x/y; fixed target yaw/height."""

    scene: CustomSceneCfg = CustomSceneCfg(num_envs=64, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
