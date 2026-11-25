"""Side-by-side render: env 0 (left) = this stage's initial checkpoint, env 1 (right) = trained checkpoint.
Both envs start every episode from the identical state (robot, plate, food, goal, masses).
  DISPLAY=:1 python scripts/play_compare.py --task Galbot-Plate-F0-v0 --init <run>/model_init.pt --trained <run>/model_1499.pt
  ... --video                 also record runs/compare_<stage>/*.mp4
  ... --eval 256 --headless   numeric gate only: trained policy on 256 envs, one episode -> success / on_frac / spills"""
import argparse
import os
import sys
import time

from isaaclab.app import AppLauncher

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--init", default=None)
ap.add_argument("--trained", required=True)
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--eval", type=int, default=0, help="N envs: headless numeric evaluation of --trained only")
ap.add_argument("--video", action="store_true")
ap.add_argument("--real_time", action="store_true", default=True)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if args.video:
    args.enable_cameras = True
app = AppLauncher(args).app
sys.excepthook = lambda *a: (sys.__excepthook__(*a), sys.stdout.flush(), os._exit(1))

import importlib.metadata as md  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

sys.path.insert(0, ROOT)
import galbot_plate  # noqa: E402,F401
from galbot_plate.mdp import food as F  # noqa: E402

compare = args.eval == 0
cfg = parse_env_cfg(args.task, num_envs=2 if compare else args.eval)
if compare:
    # only time_out: both envs always reset together, failures stay visible until the episode ends
    cfg.terminations.plate_dropped = None
    cfg.terminations.plate_tipped = None
    cfg.rewards.failure = None
    # random shape per env cannot be synced after spawning -> fixed shape per food slot, same in both envs
    for j, slot in enumerate(cfg.scene.foods.rigid_objects.values()):
        if isinstance(slot.spawn, sim_utils.MultiAssetSpawnerCfg):
            slot.spawn = slot.spawn.assets_cfg[j % len(slot.spawn.assets_cfg)]
agent = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point"), md.version("rsl-rl-lib"))

stage = args.task.split("-")[2]
genv = gym.make(args.task, cfg=cfg, render_mode="rgb_array" if args.video else None)
if args.video:
    genv = gym.wrappers.RecordVideo(
        genv, os.path.join(ROOT, "runs", f"compare_{stage}"), step_trigger=lambda s: s == 0,
        video_length=args.episodes * int(cfg.episode_length_s / (cfg.sim.dt * cfg.decimation)), disable_logger=True,
    )
env = RslRlVecEnvWrapper(genv, clip_actions=agent.clip_actions)
u = env.unwrapped


def load_policy(path):
    r = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
    r.load(path, load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False})
    return r.get_inference_policy(device=u.device)


pol_trained = load_policy(args.trained)
pol_init = load_policy(args.init) if compare else None


def sync(src=0, dst=1):
    """Copy env src's full task state into env dst (positions shifted by env origins)."""
    o = u.scene.env_origins
    shift = o[dst] - o[src]
    d = torch.tensor([dst], device=u.device)
    robot, plate, foods = u.scene["robot"], u.scene["plate"], u.scene["foods"]
    robot.write_joint_state_to_sim(robot.data.joint_pos[[src]], robot.data.joint_vel[[src]], env_ids=d)
    robot.set_joint_position_target(robot.data.joint_pos_target[[src]], env_ids=d)
    pose = plate.data.root_pose_w[[src]].clone()
    pose[:, :3] += shift
    plate.write_root_pose_to_sim(pose, d)
    plate.write_root_velocity_to_sim(torch.zeros(1, 6, device=u.device), d)
    fp = foods.data.object_link_pose_w[[src]].clone()
    fp[..., :3] += shift
    foods.write_object_link_pose_to_sim(fp, env_ids=d)
    foods.write_object_link_velocity_to_sim(torch.zeros_like(foods.data.object_link_vel_w[[src]]), env_ids=d)
    m = plate.root_physx_view.get_masses()
    m[dst] = m[src]
    plate.root_physx_view.set_masses(m, torch.tensor([dst]))
    b = F._bufs(u)
    for k in ("active", "on_prev", "was_lifted"):
        b[k][dst] = b[k][src]
    term = u.command_manager.get_term("plate_goal")
    term.pose_command_b[dst] = term.pose_command_b[src]
    u.scene.write_data_to_sim()
    u.sim.forward()
    u.scene.update(dt=u.physics_dt)


def look_at_both():
    o = u.scene.env_origins
    mid = (o[0] + o[1]) / 2 + torch.tensor([-0.05, 0.15, 0.0], device=u.device)
    side = o[1] - o[0]
    perp = torch.tensor([-side[1], side[0], 0.0], device=u.device)
    perp = perp / perp.norm().clamp(min=1e-6) * 2.2
    if perp[0] < 0:  # look from the +x side (in front of the robots)
        perp = -perp
    eye = mid + perp + torch.tensor([0, 0, 1.3], device=u.device)
    u.sim.set_camera_view(eye.tolist(), mid.tolist())
    print(f"[compare] env0 (LEFT/initial) origin {o[0].tolist()}  env1 (RIGHT/trained) origin {o[1].tolist()}", flush=True)


obs = env.get_observations()
if compare:
    sync()
    obs = env.get_observations()
    if not args.headless:
        look_at_both()
steps = int(cfg.episode_length_s / u.step_dt)
results = {0: [], 1: []}
ep = 0
while ep < (args.episodes if compare else 1):
    ever_lift = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    spills = torch.zeros(u.num_envs, device=u.device)
    min_nz = torch.ones(u.num_envs, device=u.device)
    for t in range(steps):
        t0 = time.time()
        with torch.inference_mode():
            a = pol_trained(obs)
            if compare:
                a = torch.cat([pol_init(obs)[0:1], a[1:2]])
        obs, _, dones, _ = env.step(a)
        s = F._bufs(u)  # state of the step just simulated (computed before any reset)
        ever_lift |= s["lifted"]
        spills += s["spilled"]
        min_nz = torch.minimum(min_nz, torch.where(s["grasped"], s["nz"], torch.ones_like(s["nz"])))
        last = dict(placed=s["placed"].clone(), on_frac=s["on_frac"].clone(), n=s["active"].sum(-1))
        if compare and not args.headless and args.real_time:
            time.sleep(max(0.0, u.step_dt - (time.time() - t0)))
        if dones.any():
            break
    if not compare:
        n = last["n"] > 0
        print(
            f"[eval] {args.task} {os.path.basename(args.trained)} envs={u.num_envs}: success={last['placed'].float().mean():.3f} "
            f"lifted={ever_lift.float().mean():.3f} on_frac={last['on_frac'].mean():.3f} "
            f"on_frac(food envs)={last['on_frac'][n].mean() if n.any() else float('nan'):.3f} spills/ep={spills.mean():.2f} "
            f"max_tilt_deg={torch.rad2deg(torch.acos(min_nz.clamp(-1, 1))).mean():.1f}",
            flush=True,
        )
        break
    for i, tag in ((0, "LEFT  initial"), (1, "RIGHT trained")):
        results[i].append(bool(last["placed"][i]))
        print(
            f"[compare] ep{ep} {tag}: placed={bool(last['placed'][i])} lifted={bool(ever_lift[i])} "
            f"food_on_plate={last['on_frac'][i]:.2f} (n={int(last['n'][i])}) spills={int(spills[i])} "
            f"max_tilt={torch.rad2deg(torch.acos(min_nz[i].clamp(-1, 1))):.0f}deg",
            flush=True,
        )
    ep += 1
    sync()
    obs = env.get_observations()
if compare:
    print(f"[compare] success LEFT(initial) {sum(results[0])}/{len(results[0])}  RIGHT(trained) {sum(results[1])}/{len(results[1])}", flush=True)
if args.video:  # flush the mp4 without env.close() (app teardown hangs on this machine)
    (getattr(genv, "stop_recording", None) or genv.close_video_recorder)()
os._exit(0)
