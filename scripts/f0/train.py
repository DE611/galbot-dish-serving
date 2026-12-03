"""Headless PPO training for one stage.
  python scripts/f0/train.py --task Galbot-Plate-F0-v0 --headless
  python scripts/f0/train.py --task Galbot-Plate-F1-v0 --headless --init logs/rsl_rl/galbot_plate/<F0 run>/model_1499.pt
Saves model_init.pt (the weights this stage starts from) next to the regular checkpoints, for play_compare.py."""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--num_envs", type=int, default=None)
ap.add_argument("--max_iterations", type=int, default=None)
ap.add_argument("--checkpoint_every", type=int, help="Save after each multiple of this many completed PPO updates")
source = ap.add_mutually_exclusive_group()
source.add_argument("--init", help="Previous-stage checkpoint; weights only")
source.add_argument("--resume", help="Restore models, optimizer, adaptive learning rate and update number")
ap.add_argument("--pinch_starts", help="F0 reset bank from scripted_check.py")
ap.add_argument("--pinch_probability", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--reward", choices=("legacy", "goal", "potential"), help="Use the shared serving experiment protocol")
ap.add_argument("--gamma", type=float, default=0.99)
ap.add_argument("--arm_action", choices=("joint", "tcp"), default="joint")
ap.add_argument("--bc_demos", nargs=2, metavar=("TRAIN", "VALID"), help="Fit the F0 TCP actor before PPO")
ap.add_argument("--freeze_actor_norm", action="store_true", help="Keep actor observation statistics fixed during PPO")
ap.add_argument("--log_dir", help="New directory for this run")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if args.bc_demos and (args.resume or args.arm_action != "tcp" or args.reward != "potential"
                      or args.task != "Galbot-Plate-F0-v0"):
    ap.error("--bc_demos requires F0 TCP potential training from initialization")
if args.checkpoint_every is not None and args.checkpoint_every < 1:
    ap.error("--checkpoint_every must be positive")
if not 0 <= args.pinch_probability <= 1 or bool(args.pinch_starts) != bool(args.pinch_probability):
    ap.error("Supply --pinch_starts together with --pinch_probability in (0, 1]")
if args.pinch_starts and args.task != "Galbot-Plate-F0-v0":
    ap.error("Pinch-start experiments require F0")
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
from galbot_plate.plate_env_cfg import configure_experiment  # noqa: E402

env_cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
agent = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point"), md.version("rsl-rl-lib"))
agent.max_iterations = args.max_iterations or agent.max_iterations
agent.seed = env_cfg.seed = args.seed
agent.algorithm.gamma = args.gamma
if args.reward:
    agent.algorithm.class_name = "galbot_plate.agents.ppo_diagnostics:ServingPPO"
configure_experiment(env_cfg, args.reward, args.gamma, args.arm_action)
if args.pinch_starts:
    env_cfg.events.reset_plate_food.params.update(pinch_starts=os.path.abspath(args.pinch_starts),
                                                  pinch_probability=args.pinch_probability)
stage = args.task.split("-")[2]
tag = f"{stage}_{args.reward or 'original'}_g{args.gamma}_s{args.seed}"
log_dir = os.path.join(ROOT, "logs", "rsl_rl", agent.experiment_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f") + "_" + tag)
if args.log_dir:
    log_dir = os.path.abspath(args.log_dir)
    os.makedirs(log_dir, exist_ok=False)
env_cfg.log_dir = log_dir
print(f"[train] log_dir {log_dir}", flush=True)

env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent.clip_actions)


class CountedCheckpointRunner(OnPolicyRunner):
    """RSL-RL indexes updates from zero. Filter its per-update save callback by completed count."""

    def save(self, path, infos=None):
        completed = self.current_learning_iteration + 1
        if args.checkpoint_every and completed % args.checkpoint_every and completed != self.final_update:
            return
        if args.freeze_actor_norm:
            infos = {**(infos or {}), "freeze_actor_norm": True}
        super().save(path, infos)


runner_config = agent.to_dict()
if args.checkpoint_every:
    runner_config["save_interval"] = 1
runner = CountedCheckpointRunner(env, runner_config, log_dir=log_dir, device=agent.device)
if args.init:
    print(f"[train] init weights from {args.init}", flush=True)
    runner.load(args.init, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
if args.resume:
    infos = runner.load(args.resume) or {}
    args.freeze_actor_norm |= infos.get("freeze_actor_norm", False)
    runner.current_learning_iteration += 1
    runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
    print(f"[resume] {args.resume}, next iteration={runner.current_learning_iteration}, "
          f"lr={runner.alg.learning_rate}", flush=True)
os.makedirs(log_dir, exist_ok=True)
if args.bc_demos:
    from scripts.f0.behavior_clone import fit_actor
    fit_actor(runner.alg.actor, env.unwrapped, *args.bc_demos, args.seed, log_dir)
if args.freeze_actor_norm:
    normalizer = runner.alg.actor.obs_normalizer
    normalizer.until = int(normalizer.count.item())
    print(f"[train] actor observation statistics frozen at {normalizer.until} samples", flush=True)
if args.checkpoint_every:
    runner.final_update = runner.current_learning_iteration + agent.max_iterations
    print(f"[train] checkpoint every {args.checkpoint_every} completed updates through {runner.final_update}", flush=True)
# runner.save() needs the logger, which only exists inside learn(); write the same dict directly
init_infos = {"freeze_actor_norm": True} if args.freeze_actor_norm else None
torch.save({**runner.alg.save(), "iter": runner.current_learning_iteration - 1, "infos": init_infos}, os.path.join(log_dir, "model_init.pt"))
dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent)
runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=True)
print("[train] done", flush=True)
os._exit(0)
