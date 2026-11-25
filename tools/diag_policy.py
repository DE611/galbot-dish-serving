"""Diagnose a checkpoint: gripper open fraction near the rim, TCP-rim offset (radial / vertical) at closest approach."""
import argparse, os, sys
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--task", default="Galbot-Plate-F0-v0"); ap.add_argument("--ckpt", required=True); ap.add_argument("--num_envs", type=int, default=64)
AppLauncher.add_app_launcher_args(ap); args = ap.parse_args(); args.headless = True
app = AppLauncher(args).app
sys.excepthook = lambda *a: (sys.__excepthook__(*a), sys.stdout.flush(), os._exit(1))
import importlib.metadata as md, gymnasium as gym, torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab.utils.math import quat_apply_inverse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import galbot_plate  # noqa
from galbot_plate.mdp import food as F
cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
agent = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point"), md.version("rsl-rl-lib"))
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg)); u = env.unwrapped
r = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device); r.load(args.ckpt, load_cfg={"actor": True})
pol = r.get_inference_policy(u.device)
obs = env.get_observations(); robot = u.scene["robot"]; gi = robot.find_joints("left_gripper_.*_joint")[0]
near = openn = 0; best = torch.full((u.num_envs,), 9.0, device=u.device); best_dr = torch.zeros_like(best); best_dz = torch.zeros_like(best)
for t in range(int(cfg.episode_length_s / u.step_dt)):
    with torch.inference_mode():
        a = pol(obs)
    obs, _, _, _ = env.step(a)
    pt, radial = F.rim_point(u); tcp = u.scene["ee_frame"].data.target_pos_w[:, 0]
    d = (pt - tcp).norm(dim=-1); m = d < 0.03
    near += m.sum().item(); openn += (m & (a[:, 7] >= 0)).sum().item()
    upd = d < best; best = torch.where(upd, d, best)
    rel = tcp - pt
    best_dr = torch.where(upd, (rel * radial).sum(-1), best_dr); best_dz = torch.where(upd, rel[:, 2], best_dz)
s = F._bufs(u)
print(f"[diag] steps near rim(<3cm)={near} of which gripper-open cmd={openn/max(near,1):.2f}; closest d={best.mean():.3f} radial_off={best_dr.mean():+.3f}(|{best_dr.abs().mean():.3f}|) dz={best_dz.mean():+.3f}; gripper q mean={robot.data.joint_pos[:, gi].mean():.4f}", flush=True)
os._exit(0)
