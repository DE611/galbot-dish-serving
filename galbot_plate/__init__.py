import gymnasium as gym

for _s in ("F0", "F1", "F2", "F3"):
    gym.register(
        id=f"Galbot-Plate-{_s}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={
            "env_cfg_entry_point": f"{__name__}.plate_env_cfg:Plate{_s}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:PlatePPORunnerCfg",
        },
        disable_env_checker=True,
    )
