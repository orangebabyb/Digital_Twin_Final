"""Student MDP terms for the IL pick-and-place task (observations + success)."""

from .observations import (
    object_position_in_robot_root_frame,
    target_orientation_cos_sin,
    target_position_in_robot_root_frame,
)
from .terminations import cube_placed_on_target
