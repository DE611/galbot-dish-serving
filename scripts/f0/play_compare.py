"""Side-by-side render: env 0 (left) = this stage's initial checkpoint, env 1 (right) = trained checkpoint.
Both envs start every episode from the identical state (robot, plate, food, goal, masses).
  DISPLAY=:1 python scripts/f0/play_compare.py --task Galbot-Plate-F0-v0 --init <run>/model_init.pt --trained <run>/model_1499.pt
  ... --video                 also record runs/compare_<stage>/*.mp4
  ... --eval 256 --headless   numeric gate only: trained policy on 256 envs, one episode -> success / on_frac / spills"""
import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--init", default=None)
ap.add_argument("--trained")
ap.add_argument("--random", action="store_true", help="Uniform independent actions for the numeric baseline")
ap.add_argument("--seed", type=int, default=10001, help="Evaluation environment seed")
ap.add_argument("--reward", choices=("legacy", "goal", "potential"), help="Match the training observation layout")
ap.add_argument("--gamma", type=float, default=0.99)
ap.add_argument("--arm_action", choices=("joint", "tcp"), default="joint")
ap.add_argument("--output", help="Write numeric results as JSON")
ap.add_argument("--pinch_starts", help="Evaluate F0 with one held-out open-gripper pose per environment")
ap.add_argument("--pinch_trace", action="store_true", help="Record first actions and contact duration")
ap.add_argument("--hold_pinch_arm", action="store_true", help="Hold reset arm angles for the first 5 actions")
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--eval", type=int, default=0, help="N envs: headless numeric evaluation of --trained only")
ap.add_argument("--video", action="store_true")
ap.add_argument("--real_time", action="store_true", default=True)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if args.random == bool(args.trained) or (args.eval == 0 and (args.random or not args.init)):
    ap.error("Use --trained with --init for comparison, or --eval N with exactly one of --trained and --random")
if args.eval < 0:
    ap.error("--eval must be non-negative")
if (args.pinch_starts or args.pinch_trace) and (not args.eval or args.task != "Galbot-Plate-F0-v0"):
    ap.error("Pinch diagnostics require numeric F0 evaluation")
if args.hold_pinch_arm and (not args.pinch_starts or not args.pinch_trace):
    ap.error("--hold_pinch_arm requires --pinch_starts and --pinch_trace")
if args.hold_pinch_arm and args.arm_action == "tcp":
    ap.error("--hold_pinch_arm fixes joint targets and requires --arm_action joint")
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
from galbot_plate.plate_env_cfg import configure_experiment  # noqa: E402
from isaaclab.managers import TerminationTermCfg  # noqa: E402

compare = args.eval == 0
cfg = parse_env_cfg(args.task, num_envs=2 if compare else args.eval)
cfg.seed = args.seed
configure_experiment(cfg, args.reward, args.gamma, args.arm_action)
if args.video and args.eval == 1:
    cfg.viewer.eye = (0.85, 0.61, 0.58)
    cfg.viewer.lookat = (-0.20, 0.12, 0.18)
    cfg.viewer.resolution = (800, 480)
    cfg.commands.plate_goal.debug_vis = False
if args.pinch_starts:
    cfg.events.reset_plate_food.params.update(pinch_starts=os.path.abspath(args.pinch_starts),
                                              pinch_probability=1.0, ordered_pinch_starts=True)
if not compare:
    cfg.terminations.served = TerminationTermCfg(func=F.served)
if compare:
    # only time_out: both envs always reset together, failures stay visible until the episode ends
    cfg.terminations.plate_dropped = None
    cfg.terminations.plate_tipped = None
    cfg.rewards.failure = None
    cfg.terminations.served = None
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


pol_trained = load_policy(args.trained) if args.trained else None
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
    for k in ("active", "on_prev", "was_lifted", "in_transit", "carried_near", "ever_spilled", "settled_steps"):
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
    trace = None
    if args.pinch_trace:
        from scripts.f0.pinch_trace import PinchTrace
        trace = PinchTrace(u)
        if args.hold_pinch_arm:
            robot = u.scene["robot"].data
            hold_action = (robot.joint_pos[:, trace.arm_ids] - robot.default_joint_pos[:, trace.arm_ids]) / cfg.actions.arm.scale
    finished = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    milestones = {k: torch.zeros_like(finished) for k in ("grasped", "lifted", "lifted_near", "settled", "served")}
    n_food = F._bufs(u)["active"].sum(-1).clone()
    last = dict(placed=torch.zeros_like(finished), on_frac=torch.zeros(u.num_envs, device=u.device), n=n_food)
    spills = torch.zeros(u.num_envs, device=u.device)
    min_nz = torch.ones(u.num_envs, device=u.device)
    for t in range(steps):
        t0 = time.time()
        with torch.inference_mode():
            if args.random:
                a = torch.empty(u.num_envs, env.num_actions, device=u.device).uniform_(-1, 1)
            else:
                a = pol_trained(obs)
            if compare:
                a = torch.cat([pol_init(obs)[0:1], a[1:2]])
        if args.hold_pinch_arm and t < 5:
            a = a.clone()
            a[:, :7] = hold_action
        if trace is not None:
            trace.before_action(t, ~finished, a)
        obs, _, dones, _ = env.step(a)
        s = F._bufs(u)  # state of the step just simulated (computed before any reset)
        active = ~finished
        if trace is not None:
            trace.after_action(t, active, s["grasped"])
        for name, reached in milestones.items():
            reached |= active & s[name]
        spills += active * s["spilled"]
        min_nz = torch.where(active & s["grasped"], torch.minimum(min_nz, s["nz"]), min_nz)
        for key in ("placed", "on_frac"):
            last[key] = torch.where(active, s[key], last[key])
        finished |= dones.bool()
        if compare and not args.headless and args.real_time:
            time.sleep(max(0.0, u.step_dt - (time.time() - t0)))
        if finished.all():
            break
    if not compare:
        n = last["n"] > 0
        if not finished.all():
            raise RuntimeError("Some evaluation environments did not finish their first episode")
        metrics = {k: v.float().mean().item() for k, v in milestones.items()}
        metrics.update(task=args.task, checkpoint=args.trained, policy="random" if args.random else "trained",
                       reward=args.reward, arm_action=args.arm_action, gamma=args.gamma, eval_seed=args.seed, episodes=u.num_envs,
                       success=metrics["served"], on_frac=last["on_frac"].mean().item(),
                       food_retained=last["on_frac"][n].mean().item() if n.any() else None,
                       spills_per_episode=spills.mean().item(),
                       max_tilt_deg=torch.rad2deg(torch.acos(min_nz.clamp(-1, 1))).mean().item())
        if args.pinch_starts:
            metrics["pinch_starts"] = args.pinch_starts
            metrics["hold_pinch_arm"] = args.hold_pinch_arm
        if trace is not None:
            metrics["pinch_trace"] = trace.result()
        report = json.dumps(metrics, indent=2)
        print("[eval]", report, flush=True)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as out:
                out.write(report + "\n")
        break
    for i, tag in ((0, "LEFT  initial"), (1, "RIGHT trained")):
        results[i].append(bool(milestones["served"][i]))
        print(
            f"[compare] ep{ep} {tag}: served={bool(milestones['served'][i])} lifted={bool(milestones['lifted'][i])} "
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
