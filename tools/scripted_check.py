"""Physics-first check: IK-scripted rim pinch -> lift -> carry -> lower -> release, through the real env.
Usage: python tools/scripted_check.py --task Galbot-Plate-F3-v0 --num_envs 8 [--headless] [--rim_z 0.014]"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="Galbot-Plate-F3-v0")
ap.add_argument("--num_envs", type=int, default=8)
ap.add_argument("--rim_z", type=float, default=None)
ap.add_argument("--shots", default=None, help="dir: save a viewport PNG at the end of each phase (GUI mode)")
ap.add_argument("--video_path", help="Record the first environment's camera to an MP4")
ap.add_argument("--speed", type=float, default=1.0, help="carry speed scale (>1 = faster, spills more)")
ap.add_argument("--benchmark", action="store_true", help="Use experiment endings and report first-episode success")
ap.add_argument("--arm_action", choices=("joint", "tcp"), default="joint")
ap.add_argument("--tcp_step_mm", type=float, help="Override per-axis translation limit in the scripted TCP control")
ap.add_argument("--phase_seconds", nargs=8, type=float, metavar="SECONDS",
                help="Duration of approach, descend, close, lift, carry, lower, open, retreat")
ap.add_argument("--save_pinch_starts", help="Save F0 open-gripper states at the rim after descent and exit")
ap.add_argument("--save_demos", help="Save approach through lift from successful first F0 TCP episodes")
ap.add_argument("--first-grasp-trace", help="Trace the visual demonstration expert through the end of the lift phase")
ap.add_argument("--visual_demos", help="Write aligned RGB, joint states and TCP actions for lift imitation")
ap.add_argument("--intermediate_starts", action="store_true", help="Collect contact-free starts 1–8 cm above the rim")
ap.add_argument("--seed", type=int, default=10001)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if (args.save_demos or args.visual_demos or args.first_grasp_trace) and (not args.benchmark or args.arm_action != "tcp" or args.task != "Galbot-Plate-F0-v0"
                        or args.save_pinch_starts or args.tcp_step_mm is not None):
    ap.error("--save_demos requires F0, --benchmark and standard --arm_action tcp")
if args.first_grasp_trace and (args.save_demos or args.visual_demos):
    ap.error("Trace the first grasp separately from collecting completed serving demonstrations")
if args.tcp_step_mm is not None and (args.arm_action != "tcp" or not args.tcp_step_mm > 0):
    ap.error("--tcp_step_mm requires TCP control and a positive limit")
if args.phase_seconds and any(not t >= 0.02 for t in args.phase_seconds):
    ap.error("Each phase must last at least one 0.02 s policy step")
if args.intermediate_starts and not args.save_pinch_starts:
    ap.error("--intermediate_starts requires --save_pinch_starts")
if args.save_pinch_starts and args.task != "Galbot-Plate-F0-v0":
    ap.error("--save_pinch_starts requires F0")
if args.video_path or args.visual_demos or args.first_grasp_trace:
    args.enable_cameras = True
app = AppLauncher(args).app
sys.excepthook = lambda *a: (sys.__excepthook__(*a), sys.stdout.flush(), os._exit(1))

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import galbot_plate  # noqa: E402,F401
from galbot_plate.mdp import food as F  # noqa: E402
from galbot_plate.plate_env_cfg import configure_experiment  # noqa: E402
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.utils.math import compute_pose_error, subtract_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from pxr import UsdGeom  # noqa: E402
import omni.usd  # noqa: E402

if args.rim_z is not None:
    F.RIM_Z = args.rim_z
cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
cfg.seed = args.seed
reward = "legacy" if args.benchmark else None
configure_experiment(cfg, "potential" if args.save_demos or args.visual_demos or args.first_grasp_trace else reward, 0.99, args.arm_action)
if args.visual_demos or args.first_grasp_trace:
    from galbot_plate.lift_camera import configure_lift_camera, lift_inputs
    configure_lift_camera(cfg)
if args.tcp_step_mm is not None:
    cfg.actions.arm.scale = (args.tcp_step_mm / 1000,) * 3 + cfg.actions.arm.scale[3:]
if not args.benchmark:
    cfg.terminations.plate_tipped = None
    cfg.rewards.failure = None
if args.video_path:
    cfg.viewer.eye = (0.85, 0.61, 0.58)
    cfg.viewer.lookat = (-0.20, 0.12, 0.18)
    cfg.viewer.resolution = (800, 480)
    cfg.commands.plate_goal.debug_vis = False
env = gym.make(args.task, cfg=cfg, render_mode="rgb_array" if args.video_path else None).unwrapped
obs, _ = env.reset()
if args.visual_demos or args.first_grasp_trace:
    images, states, actions = [], [], []
    for _ in range(8):
        env.sim.render()
if args.video_path:
    import imageio.v2 as imageio
    video = imageio.get_writer(args.video_path, fps=round(1 / (2 * env.step_dt)), codec="libx264", quality=8)
    for _ in range(16):
        env.render()
    video_step = 0
robot = env.scene["robot"]
arm_ids = robot.find_joints("left_arm_joint.*")[0]
tcp_body = robot.find_bodies("left_gripper_tcp_link")[0][0]
if args.arm_action == "tcp":
    tcp_scale = torch.tensor(cfg.actions.arm.scale, device=env.device)
else:
    ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose", ik_method="dls"), env.num_envs, env.device)

# finger geometry in the TCP frame (USD authored pose; physics does not write back, so use relative bounds)
stage = omni.usd.get_context().get_stage()
bb = UsdGeom.BBoxCache(0, ["default", "render", "guide"], useExtentsHint=False)
tcp_prim = stage.GetPrimAtPath("/World/envs/env_0/Robot/left_gripper_tcp_link")
for n in ("left_gripper_left_link", "left_gripper_right_link", "left_gripper_base_link"):
    pr = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/{n}")
    xf = UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(0) * UsdGeom.Xformable(tcp_prim).ComputeLocalToWorldTransform(0).GetInverse()
    r = bb.ComputeUntransformedBound(pr).ComputeAlignedRange()
    b = __import__("pxr").Gf.BBox3d(r, xf).ComputeAlignedRange()
    print(f"[geom] {n} in TCP frame min={[round(x,4) for x in b.GetMin()]} max={[round(x,4) for x in b.GetMax()]}", flush=True)
_gi = robot.find_joints('left_gripper_.*_joint')[0]
print('[drive] max_force', robot.root_physx_view.get_dof_max_forces()[0, _gi].tolist(), 'kp', robot.root_physx_view.get_dof_stiffnesses()[0, _gi].tolist(), 'kd', robot.root_physx_view.get_dof_dampings()[0, _gi].tolist(), 'maxvel', robot.root_physx_view.get_dof_max_velocities()[0, _gi].tolist(), 'actuators', {k: (v.effort_limit_sim, v.joint_names) for k, v in robot.actuators.items() if 'grip' in k}, flush=True)
q0 = env.scene["ee_frame"].data.target_quat_w[:, 0].clone()  # keep initial orientation: fingers down, open along y
plate = env.scene["plate"]
p0 = plate.data.root_pos_w.clone()
goal = F.goal_pos_w(env).clone()
yaxis = torch.tensor([0.0, 1.0, 0.0], device=env.device)


def rim(c):  # pinch point on the +y side of plate center c (fingers open along y)
    return c + yaxis * F.RIM_R + torch.tensor([0, 0, F.RIM_Z], device=env.device)


up = torch.tensor([0, 0, 0.12], device=env.device)
descent_target = rim(p0)
if args.intermediate_starts:
    heights = torch.linspace(0.011, 0.079, env.num_envs, device=env.device)
    descent_target[:, 2] += heights[torch.randperm(env.num_envs, device=env.device)]
s = args.speed
phases = [  # (name, seconds, tcp target, gripper +1 open/-1 close)
    ("approach", 1.5, rim(p0) + up, 1),
    ("descend", 1.0, descent_target, 1),
    ("close", 0.6, rim(p0), -1),
    ("lift", 1.2 / s, rim(p0) + up, -1),
    ("carry", 2.0 / s, rim(goal) + up, -1),
    ("lower", 1.2 / s, rim(goal), -1),
    ("open", 0.6, rim(goal), 1),
    ("retreat", 0.8, rim(goal) + up, 1),
]
dt = env.step_dt
if args.phase_seconds:
    phases = [(name, sec, target, grip) for (name, _, target, grip), sec in zip(phases, args.phase_seconds)]
if args.benchmark:
    phases.append(("hold", cfg.episode_length_s, rim(goal) + up, 1))
finished = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
served = torch.zeros_like(finished)
if args.save_demos:
    demo_obs, demo_actions, demo_phases = [], [], []
    simulated_steps = first_episode_steps = 0
if args.first_grasp_trace:
    from first_grasp_trace import FirstGraspTrace
    trace = FirstGraspTrace(env)
for name, sec, tgt, grip in phases:
    start = env.scene["ee_frame"].data.target_pos_w[:, 0].clone()
    n = int(sec / dt)
    for k in range(n):
        a = min(1.0, (k + 1) / (0.7 * n))  # linear interpolation, then hold
        tgt_k = start + (tgt - start) * a
        rp, rq = robot.data.root_pos_w, robot.data.root_quat_w
        des_p, des_q = subtract_frame_transforms(rp, rq, tgt_k, q0)
        ee_p, ee_q = subtract_frame_transforms(rp, rq, robot.data.body_pos_w[:, tcp_body], robot.data.body_quat_w[:, tcp_body])
        act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        if args.arm_action == "tcp":
            delta = compute_pose_error(ee_p, ee_q, des_p, des_q)
            act[:, :-1] = torch.cat(delta, dim=-1) / tcp_scale
        else:
            ik.set_command(torch.cat([des_p, des_q], -1))
            jac = robot.root_physx_view.get_jacobians()[:, tcp_body - 1, :, arm_ids]
            q_des = ik.compute(ee_p, ee_q, jac, robot.data.joint_pos[:, arm_ids])
            act[:, :-1] = (q_des - robot.data.default_joint_pos[:, arm_ids]) / cfg.actions.arm.scale
        act[:, -1] = grip
        if args.visual_demos:
            act.clamp_(-1.0, 1.0)
            if name in ("approach", "descend", "close", "lift"):
                image, state = lift_inputs(env)
                images.append(image.cpu().clone())
                states.append(state.cpu().clone())
                actions.append(act.cpu().clone())
        if args.save_demos:
            # Store the previous action in the same bounded coordinates as the teaching target.
            act.clamp_(-1.0, 1.0)
            if name in ("approach", "descend", "close", "lift"):
                demo_obs.append(obs["policy"].cpu().clone())
                demo_actions.append(act.cpu().clone())
                demo_phases.append(name)
            simulated_steps += env.num_envs
            first_episode_steps += int((~finished).sum())
        if args.video_path and (not args.benchmark or not finished[0]):
            if video_step % 2 == 0:
                video.append_data(env.render())
            video_step += 1
        if args.first_grasp_trace:
            act.clamp_(-1., 1.)
            trace.before(act, ~finished)
        obs, _, terminated, truncated, _ = env.step(act)
        if args.first_grasp_trace:
            trace.after(~(finished | terminated | truncated))
        if args.benchmark:
            served |= ~finished & F._bufs(env)["served"]
            finished |= terminated | truncated
            if finished.all():
                break
        if os.environ.get("DBG2") and name in ("close", "lift") and k % 6 == 0:
            gi = robot.find_joints("left_gripper_.*_joint")[0]
            fl = env.scene["finger_l"].data.force_matrix_w[0, 0, 0]; fr = env.scene["finger_r"].data.force_matrix_w[0, 0, 0]
            print(f"  dbg2 {name} k={k} gq={[round(x, 4) for x in robot.data.joint_pos[0, gi].tolist()]} gtgt={[round(x, 4) for x in robot.data.joint_pos_target[0, gi].tolist()]} "
                  f"gtau={[round(x, 1) for x in robot.data.applied_torque[0, gi].tolist()]} fL={[round(x, 1) for x in fl.tolist()]} fR={[round(x, 1) for x in fr.tolist()]} "
                  f"netL={[round(x, 1) for x in env.scene['finger_l'].data.net_forces_w[0, 0].tolist()]} netR={[round(x, 1) for x in env.scene['finger_r'].data.net_forces_w[0, 0].tolist()]} nz={F.plate_normal_z(env)[0]:.3f} pz={plate.data.root_pos_w[0, 2]:.3f}", flush=True)
        if os.environ.get("DBG") and name in ("approach",) and k % 15 == 0:
            print("  dbg", k, "tcp", [round(x, 3) for x in env.scene["ee_frame"].data.target_pos_w[0, 0].tolist()], "tgt", [round(x, 3) for x in tgt_k[0].tolist()],
                  "q", [round(x, 2) for x in robot.data.joint_pos[0, arm_ids].tolist()], "qdes", [round(x, 2) for x in robot.data.joint_pos_target[0, arm_ids].tolist()], "body_tcp", [round(x, 3) for x in robot.data.body_pos_w[0, tcp_body].tolist()], "torso", [round(x, 3) for x in robot.data.body_pos_w[0, robot.find_bodies("torso_base_link")[0][0]].tolist()], "legs", [round(x, 3) for x in robot.data.joint_pos[0, :4].tolist()], robot.joint_names[:4], flush=True)
    if name == "lift" and args.first_grasp_trace:
        trace.save(args.first_grasp_trace)
        break
    if name == "descend" and args.save_pinch_starts:
        if args.video_path:
            video.close()
        tcp = env.scene["ee_frame"].data.target_pos_w[:, 0]
        distance = (tcp - F.rim_point(env)[0]).norm(dim=-1)
        in_range = (distance >= 0.01) & (distance <= 0.08) if args.intermediate_starts else distance < 0.008
        valid = in_range & ~F.finger_contact(env).any(-1)
        if not valid.any():
            raise RuntimeError("No contact-free states within the collection distance range")
        pose = plate.data.root_pose_w.clone()
        pose[:, :3] -= env.scene.env_origins
        torch.save({"joint_names": list(robot.joint_names), "joint_pos": robot.data.joint_pos[valid].cpu(),
                    "plate_pose": pose[valid].cpu(), "rim_distance_m": distance[valid].cpu()}, args.save_pinch_starts)
        print(f"[pinch starts] saved {int(valid.sum())}/{env.num_envs}; max TCP distance "
              f"{1000 * distance[valid].max().item():.1f} mm", flush=True)
        os._exit(0)
    if args.shots:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        os.makedirs(args.shots, exist_ok=True)
        o = env.scene.env_origins[0]
        g = rim(p0)[0] if name in ("descend", "close", "lift") else o + torch.tensor([-0.05, 0.3, 0.02], device=env.device)
        eye = g + torch.tensor([0.12, 0.0, 0.01], device=env.device) if name in ("descend", "close", "lift") else o + torch.tensor([0.25, 0.55, 0.18], device=env.device)
        env.sim.set_camera_view(eye.tolist(), g.tolist())
        for _ in range(3):
            app.update()
        capture_viewport_to_file(get_active_viewport(), os.path.join(args.shots, f"{len(os.listdir(args.shots)):02d}_{name}.png"))
        for _ in range(3):
            app.update()
    st = F._state(env)
    if os.environ.get("DBG3") and name in ("descend", "close"):
        from isaaclab.utils.math import euler_xyz_from_quat
        yaw = euler_xyz_from_quat(plate.data.root_quat_w)[2]
        seg = torch.remainder(torch.rad2deg(torch.atan2(torch.ones_like(yaw), torch.zeros_like(yaw)) - yaw), 22.5)
        zz = plate.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        for i in range(env.num_envs):
            print(f"   env{i:02d} yaw={torch.rad2deg(yaw[i]):7.1f} pinch_offset_from_segment_center={seg[i]:5.1f} plate_z={zz[i]:.3f} nz={st['nz'][i]:.2f} grip={robot.data.joint_pos[i, -3]:.4f}", flush=True)
    z = plate.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    err = (env.scene["ee_frame"].data.target_pos_w[:, 0] - tgt).norm(dim=-1)
    g = robot.data.joint_pos[:, robot.find_joints("left_gripper_.*_joint")[0]]
    print(
        f"[{name:8s}] tcp_err={err.mean():.3f} plate_z={z.mean():.3f}(min {z.min():.3f}) nz_min={st['nz'].min():.3f} "
        f"grasped={st['grasped'].float().mean():.2f} on_frac={st['on_frac'].mean():.2f}(min {st['on_frac'].min():.2f}) "
        f"n_food={F._bufs(env)['active'].sum(-1).float().mean():.1f} grip={g.mean():.4f} "
        f"placed={st['placed'].float().mean():.2f} d_goal={st['d_goal'].mean():.3f}",
        flush=True,
    )
    if args.benchmark and finished.all():
        break
if args.benchmark and not args.first_grasp_trace:
    print(f"[IK] served={served.sum().item()}/{env.num_envs} eval_seed={args.seed}", flush=True)
if args.video_path:
    video.close()
    if args.benchmark:
        print(f"[video] env 0 served={bool(served[0])}", flush=True)
if args.save_demos:
    if not served.any():
        raise RuntimeError("No successful demonstrations")
    ids = served.nonzero().flatten().cpu()
    data = dict(observations=torch.stack(demo_obs)[:, ids], actions=torch.stack(demo_actions)[:, ids],
                phase=demo_phases, env_ids=ids, seed=args.seed, environments=env.num_envs,
                simulated_steps=simulated_steps, first_episode_steps=first_episode_steps,
                arm_action="tcp", scale=tuple(cfg.actions.arm.scale), task=args.task)
    with open(args.save_demos, "xb") as f:
        torch.save(data, f)
    print(f"[demos] {tuple(data['actions'].shape)} simulated steps={simulated_steps}", flush=True)
if args.visual_demos:
    from pathlib import Path
    directory = Path(args.visual_demos)
    directory.mkdir(parents=True, exist_ok=True)
    for idx in served.nonzero().flatten().tolist():
        path = directory / f"seed{args.seed}_env{idx}.pt"
        with path.open("xb") as stream:
            torch.save(dict(rgb=torch.stack([im[idx] for im in images]),
                            state=torch.stack([s[idx] for s in states]),
                            action=torch.stack([a[idx] for a in actions]),
                            seed=args.seed, env_id=idx, dt=dt), stream)
    print(f"[visual demonstrations] {int(served.sum())}/{env.num_envs} in {directory}", flush=True)
print("[done]", flush=True)
os._exit(0)
