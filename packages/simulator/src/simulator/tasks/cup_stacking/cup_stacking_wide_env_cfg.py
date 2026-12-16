"""Group 1, iteration 2: cup stacking with the evaluation's randomization ranges.

The default recording configuration (CupStackingEnvCfg) randomizes the cups over a few centimetres and the
light over a narrow band, much less than eval/cup_stacking_eval.py. This variant records over the same
ranges as the evaluation file so the dataset covers the evaluation distribution:

- each cup within +-0.10 m (x and y) of the evaluation's nominal position
  (blue cup 8.90, 6.48; pink cup 9.10, 6.48), at least 11 cm apart;
- RectLight intensity 2500-8000 and colour temperature 3000-6500 K;
- task text by name or by colour with equal probability.

Robot, cameras, action space and success check are inherited unchanged (rollout contract).
"""

from isaaclab.utils import configclass

from .cup_stacking_env_cfg import CupStackingEnvCfg

EVAL_BLUE_CUP_POS = (8.90, 6.48, 1.0)
EVAL_PINK_CUP_POS = (9.10, 6.48, 1.0)


@configclass
class CupStackingWideEnvCfg(CupStackingEnvCfg):
    """Cup stacking recorded over the evaluation file's object, light and wording ranges."""

    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    blue_cup_pose_range: dict[str, tuple[float, float]] = {"x": (-0.10, 0.10), "y": (-0.10, 0.10), "z": (0.0, 0.0)}
    pink_cup_pose_range: dict[str, tuple[float, float]] = {"x": (-0.10, 0.10), "y": (-0.10, 0.10), "z": (0.0, 0.0)}
    light_intensity_range: tuple[float, float] = (2500.0, 8000.0)
    light_color_temperature_range: tuple[float, float] = (3000.0, 6500.0)

    def __post_init__(self) -> None:
        # Offsets are applied to init_state.pos, so centre the cups where the evaluation centres them.
        self.scene.blue_cup.init_state.pos = EVAL_BLUE_CUP_POS
        self.scene.pink_cup.init_state.pos = EVAL_PINK_CUP_POS
        super().__post_init__()
