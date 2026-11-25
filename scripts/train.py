"""Headless PPO training for one stage.
  python scripts/train.py --task Galbot-Plate-F0-v0 --headless
  python scripts/train.py --task Galbot-Plate-F1-v0 --headless --init logs/rsl_rl/galbot_plate/<F0 run>/model_1499.pt
Saves model_init.pt (the weights this stage starts from) next to the regular checkpoints, for play_compare.py."""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--num_envs", type=int, default=None)
ap.add_argument("--max_iterations", type=int, default=None)
ap.add_argument("--init", default=None, help="checkpoint to start from (previous stage); weights only")
ap.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app
# app.close() hangs on this machine and a crash must not keep the GPU busy
sys.excepthook = lambda *a: (sys.__excepthook__(*a), sys.stdout.flush(), os._exit(1))

import importlib.metadata as md  # noqa: E402
from datetime import datetime  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

sys.path.insert(0, ROOT)
import galbot_plate  # noqa: E402,F401

env_cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
agent = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point"), md.version("rsl-rl-lib"))
agent.max_iterations = args.max_iterations or agent.max_iterations
agent.seed = env_cfg.seed = args.seed
stage = args.task.split("-")[2]
log_dir = os.path.join(ROOT, "logs", "rsl_rl", agent.experiment_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{stage}")
env_cfg.log_dir = log_dir
print(f"[train] log_dir {log_dir}", flush=True)

env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent.clip_actions)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=log_dir, device=agent.device)
if args.init:
    print(f"[train] init weights from {args.init}", flush=True)
    runner.load(args.init, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
os.makedirs(log_dir, exist_ok=True)
# runner.save() needs the logger, which only exists inside learn(); write the same dict directly
torch.save({**runner.alg.save(), "iter": 0, "infos": None}, os.path.join(log_dir, "model_init.pt"))
dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent)
runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=True)
print("[train] done", flush=True)
os._exit(0)
