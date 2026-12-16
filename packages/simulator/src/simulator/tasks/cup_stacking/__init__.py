import gymnasium as gym


gym.register(
    id="HCIS-CupStacking-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_env_cfg:CupStackingEnvCfg",
    },
)

# Group 1, iteration 2: same task, recorded over the evaluation file's ranges.
gym.register(
    id="HCIS-CupStacking-Wide-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_wide_env_cfg:CupStackingWideEnvCfg",
    },
)
