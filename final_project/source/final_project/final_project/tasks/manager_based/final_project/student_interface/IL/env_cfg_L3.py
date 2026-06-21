"""IL Level 3 — student environment config (L2 + platform height randomization)."""

from final_project.tasks.manager_based.final_project.env.il_eval_env import ILEvalEnvL3Cfg
from isaaclab.utils import configclass

from ._common import ActionsCfg, CustomSceneCfg, ObservationsCfg


@configclass
class EnvCfg(ILEvalEnvL3Cfg):
    """IL Level 3 — L2 + source/target platform height randomized ∈[0, 0.3] m."""

    scene: CustomSceneCfg = CustomSceneCfg(num_envs=64, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
