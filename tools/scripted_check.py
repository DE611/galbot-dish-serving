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
ap.add_argument("--speed", type=float, default=1.0, help="carry speed scale (>1 = faster, spills more)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app
sys.excepthook = lambda *a: (sys.__excepthook__(*a), sys.stdout.flush(), os._exit(1))

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import galbot_plate  # noqa: E402,F401
from galbot_plate.mdp import food as F  # noqa: E402
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.utils.math import subtract_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from pxr import UsdGeom  # noqa: E402
import omni.usd  # noqa: E402

if args.rim_z is not None:
    F.RIM_Z = args.rim_z
cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
cfg.terminations.plate_tipped = None
cfg.rewards.failure = None
env = gym.make(args.task, cfg=cfg).unwrapped
env.reset()
robot = env.scene["robot"]
arm_ids = robot.find_joints("left_arm_joint.*")[0]
tcp_body = robot.find_bodies("left_gripper_tcp_link")[0][0]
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
s = args.speed
phases = [  # (name, seconds, tcp target, gripper +1 open/-1 close)
    ("approach", 1.5, rim(p0) + up, 1),
    ("descend", 1.0, rim(p0), 1),
    ("close", 0.6, rim(p0), -1),
    ("lift", 1.2 / s, rim(p0) + up, -1),
    ("carry", 2.0 / s, rim(goal) + up, -1),
    ("lower", 1.2 / s, rim(goal), -1),
    ("open", 0.6, rim(goal), 1),
    ("retreat", 0.8, rim(goal) + up, 1),
]
dt = env.step_dt
for name, sec, tgt, grip in phases:
    start = env.scene["ee_frame"].data.target_pos_w[:, 0].clone()
    n = int(sec / dt)
    for k in range(n):
        a = min(1.0, (k + 1) / (0.7 * n))  # linear interpolation, then hold
        tgt_k = start + (tgt - start) * a
        rp, rq = robot.data.root_pos_w, robot.data.root_quat_w
        des_p, des_q = subtract_frame_transforms(rp, rq, tgt_k, q0)
        ee_p, ee_q = subtract_frame_transforms(rp, rq, robot.data.body_pos_w[:, tcp_body], robot.data.body_quat_w[:, tcp_body])
        ik.set_command(torch.cat([des_p, des_q], -1))
        jac = robot.root_physx_view.get_jacobians()[:, tcp_body - 1, :, arm_ids]
        q_des = ik.compute(ee_p, ee_q, jac, robot.data.joint_pos[:, arm_ids])
        act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        act[:, :7] = (q_des - robot.data.default_joint_pos[:, arm_ids]) / 0.5
        act[:, 7] = grip
        env.step(act)
        if os.environ.get("DBG2") and name in ("close", "lift") and k % 6 == 0:
            gi = robot.find_joints("left_gripper_.*_joint")[0]
            fl = env.scene["finger_l"].data.force_matrix_w[0, 0, 0]; fr = env.scene["finger_r"].data.force_matrix_w[0, 0, 0]
            print(f"  dbg2 {name} k={k} gq={[round(x, 4) for x in robot.data.joint_pos[0, gi].tolist()]} gtgt={[round(x, 4) for x in robot.data.joint_pos_target[0, gi].tolist()]} "
                  f"gtau={[round(x, 1) for x in robot.data.applied_torque[0, gi].tolist()]} fL={[round(x, 1) for x in fl.tolist()]} fR={[round(x, 1) for x in fr.tolist()]} "
                  f"netL={[round(x, 1) for x in env.scene['finger_l'].data.net_forces_w[0, 0].tolist()]} netR={[round(x, 1) for x in env.scene['finger_r'].data.net_forces_w[0, 0].tolist()]} nz={F.plate_normal_z(env)[0]:.3f} pz={plate.data.root_pos_w[0, 2]:.3f}", flush=True)
        if os.environ.get("DBG") and name in ("approach",) and k % 15 == 0:
            print("  dbg", k, "tcp", [round(x, 3) for x in env.scene["ee_frame"].data.target_pos_w[0, 0].tolist()], "tgt", [round(x, 3) for x in tgt_k[0].tolist()],
                  "q", [round(x, 2) for x in robot.data.joint_pos[0, arm_ids].tolist()], "qdes", [round(x, 2) for x in q_des[0].tolist()], "body_tcp", [round(x, 3) for x in robot.data.body_pos_w[0, tcp_body].tolist()], "torso", [round(x, 3) for x in robot.data.body_pos_w[0, robot.find_bodies("torso_base_link")[0][0]].tolist()], "legs", [round(x, 3) for x in robot.data.joint_pos[0, :4].tolist()], robot.joint_names[:4], flush=True)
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
print("[done]", flush=True)
os._exit(0)
