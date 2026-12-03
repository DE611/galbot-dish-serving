"""Record continuous Stage 1 demonstrations with an actuated X/Y/yaw base."""
import argparse
import json
from multiprocessing.connection import Connection
import math
import os
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--profile", type=int, choices=(0, 1, 2), help="Override the round-robin route profile.")
parser.add_argument("--regrasp", action="store_true", help="Return tilted lifts to A and grasp a level rim facet before departure.")
parser.add_argument("--support-speed", choices=("pose", "physics"), default="pose",
                    help="Vertical speed estimator for reopening on A. The first collection used physics.")
parser.add_argument("--fixed-rim", action="store_true")
parser.add_argument("--hand-rim", action="store_true")
parser.add_argument("--rim-errors", action="store_true")
parser.add_argument("--correction-fd", type=int, help="Accept real policy prefixes via a private pipe and record recovery to a level lift at A")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab.utils.math import compute_pose_error, quat_apply, quat_apply_inverse, quat_mul, quat_from_matrix, subtract_frame_transforms
from isaaclab_tasks.utils import parse_env_cfg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.controllers.rim_anchor import select_plate_anchor, anchor_target
from galbot_plate.lift_camera import lift_inputs
from galbot_plate.mobile_env_cfg import docked, expert_route, mobile_cameras
from galbot_plate.mdp import food

PHASES = ("approach_A", "descend_A", "pinch", "lift", "drive", "align_B", "lower_B", "release_B")


RECOVERY_PHASES = ("return_to_A", "open_on_A", "clear_rim_A")


def level_grasp(plate_q, initial_wrist, attempt):
    # The simulated rim has 16 flat walls. Clamp the pads parallel to a wall,
    # with TCP +X pointing down and TCP Y perpendicular to that wall.
    yaw = torch.atan2(2 * (plate_q[:, 0] * plate_q[:, 3] + plate_q[:, 1] * plate_q[:, 2]),
                      1 - 2 * (plate_q[:, 2].square() + plate_q[:, 3].square()))
    spacing = 2 * math.pi / 16
    facet = torch.round((math.pi / 2 - yaw) / spacing) + (attempt - 1)
    angle = yaw + facet * spacing
    radial = torch.stack((angle.cos(), angle.sin(), torch.zeros_like(yaw)), dim=1)
    down = torch.zeros_like(radial)
    down[:, 2] = -1
    initial_y = quat_apply(initial_wrist, initial_wrist.new_tensor([0., 1., 0.]).expand_as(radial))
    hand_y = torch.where(((initial_y * radial).sum(1) > 0)[:, None], radial, -radial)
    rotation = torch.stack((down, hand_y, torch.cross(down, hand_y, dim=1)), dim=2)
    offset = food.RIM_R * radial
    offset[:, 2] = food.RIM_Z
    return offset, quat_from_matrix(rotation)


def run():
    args.out.mkdir(parents=True, exist_ok=False)
    task = "Galbot-Plate-Mobile-F0-v0"
    cfg = parse_env_cfg(task, num_envs=args.num_envs)
    cfg.seed = args.seed
    if args.regrasp:
        cfg.episode_length_s = 40.
    mobile_cameras(cfg)
    env = gym.make(task, cfg=cfg).unwrapped
    env.reset(seed=args.seed)
    for _ in range(8):
        env.sim.render()
    n, device, dt = env.num_envs, env.device, env.step_dt
    ids = torch.arange(n, device=device)
    robot = env.scene["robot"]
    chassis = robot.find_bodies("base_link")[0][0]
    origin = env.scene.env_origins
    plate = env.scene["plate"].data
    local_anchor = select_plate_anchor(plate.root_quat_w) if args.fixed_rim else None
    ee = env.scene["ee_frame"].data
    start = robot.data.body_link_pos_w[:, chassis].clone()
    p0 = plate.root_pos_w.clone()
    previous_height = p0[:, 2] - origin[:, 2] - food.TABLE_Z
    goal = food.goal_pos_w(env).clone()
    q0 = ee.target_quat_w[:, 0].clone()
    goal_local = goal - origin
    rim_offset = goal.new_tensor([0., food.RIM_R, food.RIM_Z])
    above = goal.new_tensor([0., 0., .127])
    locked = p0 + rim_offset
    rim_offset = rim_offset.expand_as(locked).clone()
    initial_q = q0.clone()
    phase_names = PHASES + RECOVERY_PHASES if args.regrasp else PHASES
    arm_in_base = torch.zeros_like(locked)
    fixed_q = q0.clone()
    idx = ids % 3 if args.profile is None else torch.full_like(ids, args.profile)
    duration = goal.new_tensor([7.5, 6.25, 5.5])[idx]
    turn = goal.new_tensor([0., 8., -8.])[idx] * math.pi / 180
    scale = goal.new_tensor(cfg.actions.arm.scale)
    cap = goal.new_tensor([.022, .016, .010, .015, .015, .026, .016, .012, .009, .006, .012])
    phase = torch.zeros_like(ids)
    grasp_mode = torch.zeros_like(ids)
    touch_run = torch.zeros_like(ids)
    high_run = torch.zeros_like(ids)
    attempts = torch.zeros_like(ids)
    tilt_run = torch.zeros_like(ids)
    opened_at = torch.zeros_like(ids)
    supported_run = torch.zeros_like(ids)
    level_limit = math.cos(math.radians(5 if args.regrasp else 10))
    depart = torch.full_like(ids, -1)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    length = torch.zeros_like(ids)
    served = torch.zeros_like(alive)
    ending = torch.zeros_like(ids)
    names = ("rgb", "joints", "action", "phase", "base_xyz", "base_quat", "base_measured_twist",
             "goal_in_base", "tcp_xyz", "plate_xyz", "normal_z", "contact", "base_command", "route_fraction", "tcp_quat", "plate_quat")
    names += ("grasp_target_xyz", "grasp_target_quat", "grasp_mode")
    hist = {k:[] for k in names}
    wide = []
    policy = Connection(args.correction_fd) if args.correction_fd is not None else None
    if policy:
        assert args.regrasp
        phase.fill_(11)
        phase_names += ("policy_prefix", "reopen_clear")
        cap = torch.cat((cap, cap.new_tensor([.01, .012])))
    takeover = torch.full_like(ids, -1)
    missed_steps = torch.zeros_like(ids)
    trigger_error = torch.zeros_like(duration)
    clear_target = torch.zeros_like(locked)
    for step in range(min(550, env.max_episode_length) if policy else env.max_episode_length):
        base = robot.data.body_link_pos_w[:, chassis]
        bq = robot.data.body_link_quat_w[:, chassis]
        twist = robot.data.body_link_vel_w[:, chassis][:, [0, 1, 5]]
        tcp = ee.target_pos_w[:, 0]
        rim = plate.root_pos_w + rim_offset
        z = plate.root_pos_w[:, 2] - origin[:, 2] - food.TABLE_Z
        contact = food.finger_contact(env)
        hold = contact.all(-1)
        nz = food.plate_normal_z(env)
        goal_dist = (plate.root_pos_w[:, :2] - goal[:, :2]).norm(dim=1)
        if policy:
            rgb, joints = lift_inputs(env)
            goal_rel = quat_apply_inverse(bq, goal-base)
            miss_error = (tcp-food.rim_point(env)[0]).norm(dim=1)
            switch = (alive & (phase == 11) & (missed_steps >= 3) & (miss_error > .02)
                      & ~contact.any(dim=1) & (z.abs() < .005))
            if switch.any():
                takeover[switch] = step
                trigger_error[switch] = miss_error[switch]
                clear_target[switch] = tcp[switch]
                clear_target[switch, 2] = torch.maximum(tcp[switch, 2], rim[switch, 2] + .04)
                offset, wrist = level_grasp(plate.root_quat_w[switch], initial_q[switch], torch.ones_like(ids[switch]))
                q0[switch], rim_offset[switch] = wrist, offset
                grasp_mode[switch] = 1
                rim = plate.root_pos_w + rim_offset
                phase[switch] = 12
            phase[(phase == 12) & (step-takeover >= 16) & ~contact.any(dim=1)] = 0
            if step % 8 == 0 and ((phase == 11) & alive).any():
                obs = (rgb, torch.cat((joints, goal_rel, twist), dim=1))
                if args.rim_errors or args.hand_rim:
                    point = plate.root_pos_w-origin
                    if args.fixed_rim:
                        point = anchor_target(point, plate.root_quat_w, local_anchor)
                    obs += (tcp-origin, point)
                if args.hand_rim:
                    obs += (ee.target_quat_w[:, 0],)
                policy.send(tuple(t.cpu().numpy() for t in obs))
                chunk = torch.as_tensor(policy.recv(), device=device)
        phase[(phase == 0) & ((tcp-rim-above).norm(dim=1) < .004)] = 1
        close = (phase == 1) & ((tcp-rim).norm(dim=1) <= .0015)
        locked[close] = rim[close]
        phase[close] = 2
        touch_run = torch.where((phase == 2) & hold, touch_run+1, 0)
        phase[(phase == 2) & (touch_run >= 24)] = 3
        if args.regrasp:
            tilt_run = torch.where((phase == 3) & (z > .012) & (nz < level_limit), tilt_run + 1, 0)
            retry = alive & (phase == 3) & (tilt_run >= 8) & (attempts < 2)
            attempts += retry.long()
            phase[retry] = 8
            # Lower the held rim at A before opening. Wait for the plate to be
            # close to the tabletop, almost flat and at rest.
            vertical_speed = ((z - previous_height) / dt if args.support_speed == "pose"
                              else plate.root_lin_vel_w[:, 2])
            previous_height = z
            supported = ((phase == 8) & (z.abs() < .005) & (nz > math.cos(math.radians(3)))
                         & (vertical_speed.abs() < .02))
            supported_run = torch.where(supported, supported_run + 1, 0)
            open_now = (phase == 8) & (supported_run >= 5)
            opened_at[open_now] = step
            phase[open_now] = 9
            phase[(phase == 9) & (step - opened_at >= 20)] = 10
            clear = ((phase == 10) & (tcp[:, 2] - origin[:, 2] > .125)
                     & ~contact.any(dim=1) & (z.abs() < .005) & (nz > math.cos(math.radians(3))))
            if clear.any():
                offset, wrist = level_grasp(plate.root_quat_w[clear], initial_q[clear], attempts[clear])
                rim_offset[clear] = offset
                q0[clear] = wrist
                grasp_mode[clear] = attempts[clear]
                rim = plate.root_pos_w + rim_offset
                phase[clear] = 0
        high_run = torch.where((phase == 3) & hold & (z >= .10) & (nz >= level_limit), high_run+1, 0)
        launch = alive & (phase == 3) & (high_run >= 15)
        phase[launch] = 4
        depart[launch] = step
        desired_transport = locked + above
        arm_in_base[launch] = quat_apply_inverse(bq[launch], (desired_transport-base)[launch])
        # The physical chassis starts at identity yaw. Hold initial wrist orientation in chassis axes.
        fixed_q[launch] = subtract_frame_transforms(base[launch], bq[launch], tcp[launch], q0[launch])[1]
        rel = base - start
        drive, u = expert_route((step-depart)*dt, duration, turn, idx != 0, rel, bq)
        moving = (phase >= 4) & (phase <= 7) & alive
        cmd = torch.where(moving[:, None], drive, 0.)
        parked = (u >= 1) & docked(env)
        phase[(phase == 4) & parked & hold] = 5
        phase[(phase == 5) & hold & (goal_dist < .009)] = 6
        phase[(phase == 6) & hold & (goal_dist < .02) & (z < .009)] = 7

        transport = base + quat_apply(bq, arm_in_base)
        align = goal + rim_offset + above
        align[:, :2] = tcp[:, :2] + goal[:, :2] - plate.root_pos_w[:, :2]
        lower = align.clone()
        lower[:, 2] = goal[:, 2] + food.RIM_Z
        targets = torch.stack((rim+above, rim, locked, locked+above, transport, align, lower, goal+rim_offset+above,
                               locked, locked, locked+above), dim=1)
        if policy:
            targets = torch.cat((targets, torch.stack((tcp, clear_target), dim=1)), dim=1)
        shift = targets[ids, phase]-tcp
        target = tcp + shift*(cap[phase]/shift.norm(dim=1).clamp_min(1e-6)).clamp_max(1)[:, None]
        target_q = torch.where((phase == 4)[:, None], quat_mul(bq, fixed_q), q0)
        rp, rq = robot.data.root_pos_w, robot.data.root_quat_w
        bp, bquat = subtract_frame_transforms(rp, rq, tcp, ee.target_quat_w[:, 0])
        dp, dquat = subtract_frame_transforms(rp, rq, target, target_q)
        delta = compute_pose_error(bp, bquat, dp, dquat)
        grip = torch.where(((phase >= 2) & (phase < 7)) | (phase == 8), -1., 1.)
        action = torch.cat(((torch.cat(delta, dim=1)/scale).clamp(-1, 1), grip[:, None], cmd), dim=1)
        if policy:
            prefix = (phase == 11) & alive
            action[prefix] = chunk[prefix, step % 8]
            missed = prefix & (action[:, 6] < 0) & (miss_error > .02) & ~contact.any(dim=1)
            missed_steps = torch.where(missed, missed_steps + 1, 0)
        else:
            rgb, joints = lift_inputs(env)
        goal_rel = quat_apply_inverse(bq, goal-base)
        values = (rgb, joints, action, phase, base-origin, bq, twist, goal_rel, tcp-origin, plate.root_pos_w-origin, nz, contact, action[:, 7:], u, ee.target_quat_w[:, 0], plate.root_quat_w)
        # The nominal pinch pose stays defined during transport; phase-specific
        # arm waypoints (e.g. raising, lowering) are separate. Prefixes are unlabeled.
        values += (rim-origin, q0, torch.where(phase==11, -1, grasp_mode))
        for k, v in zip(names, values):
            hist[k].append(v.detach().to("cpu", copy=True))
        if not policy and step%2 == 0:
            wide.append(env.scene["overview"].data.output["rgb"][..., :3].to("cpu", copy=True))
        _, _, term, trunc, _ = env.step(action)
        served |= alive & env.termination_manager.get_term("served")
        ending[alive & env.termination_manager.get_term("plate_tipped")] = 1
        ending[alive & env.termination_manager.get_term("plate_dropped")] = 2
        ending[alive & trunc] = 3
        length += alive.long()
        alive &= ~(term | trunc)
        if policy:
            alive &= ~launch
        if step%200 == 0:
            print("STEP", step, "phase", phase.tolist(), "y", rel[:, 1].tolist(), flush=True)
        if not alive.any():
            break
    rows = []
    for i in range(n):
        end = int(length[i])
        ep = {k:torch.stack([v[i] for v in seq[:end]]) for k, seq in hist.items()}
        if policy:
            begin, lifted = int(takeover[i]), int(depart[i])
            row = dict(seed=args.seed, env_id=i, takeover=begin, level_lift=lifted, frames=end,
                       trigger_error_m=float(trigger_error[i]), eligible=begin >= 0, recovered=lifted > begin >= 0)
            if row["recovered"]:
                # Include the final qualifying observation. Phase 4 starts at u=0 and the
                # expert label at that boundary is excluded by the training index.
                ep.update(seed=args.seed, phase_names=phase_names,
                          instruction="Pick up the empty plate at table A, drive to table B, and set it down at the target.")
                torch.save(ep, args.out / f"env{i}.pt")
            rows.append(row)
            continue
        ep["overview_rgb_25hz"]=torch.stack([v[i] for v in wide[:(end+1)//2]])
        ep.update(seed=args.seed, env_id=i, dt=dt, phase_names=phase_names, goal_local_xyz=goal_local[i].cpu(),
                  instruction="Pick up the empty plate at table A, drive to table B, and set it down at the target.",
                  base_command_axes=("scene_x_mps", "scene_y_mps", "yaw_radps"),
                  state_joint_names=[robot.joint_names[j] for j in robot.find_joints(
                      ["left_arm_joint.*", "left_gripper_.*_joint"], preserve_order=True)[0]],
                  path_duration_s=float(duration[i]), peak_yaw_deg=float(turn[i]*180/math.pi))
        ph = ep["phase"]
        drive = ph == 4
        at = ep["base_xyz"]-ep["base_xyz"][0]
        holds = ep["contact"].all(-1)
        height = ep["plate_xyz"][:, 2] - food.TABLE_Z
        tilt = torch.rad2deg(torch.acos(ep["normal_z"].clamp(-1, 1)))
        arrived = (ph >= 5) & (ph <= 7)
        travel = float(-at[:, 1].min())
        paired_arrival = bool((arrived & holds & ((ep["plate_xyz"][:, :2]-ep["plate_xyz"][0, :2]).norm(dim=1) > .85)).any())
        physical_served = bool(served[i]) and paired_arrival and travel > 1.10
        row = dict(env_id=i, seed=args.seed, frames=end, profile=int(idx[i]), departed=bool(drive.any()),
                 chassis_travel_m=travel, parked_with_plate=paired_arrival, placed_on_B=physical_served,
                 environment_served=bool(served[i]), last_phase=phase_names[int(ph[-1])],
                 ending="served" if served[i] else ("unfinished", "tipped", "dropped", "timeout")[int(ending[i])])
        if drive.any():
            row.update(drive_min_height_cm=float(100*height[drive].min()), drive_peak_tilt_deg=float(tilt[drive].max()),
                       drive_contact_fraction=float(holds[drive].float().mean()),
                       drive_level_fraction=float((tilt[drive] <= 10).float().mean()),
                       drive_height8_fraction=float((height[drive] >= .08).float().mean()),
                       max_speed_mps=float(ep["base_measured_twist"][drive, :2].norm(dim=1).max()))
        row["quality_served"] = (
            physical_served
            and row["drive_contact_fraction"] == 1
            and row["drive_level_fraction"] >= .95
            and row["drive_height8_fraction"] >= .95
        )
        if args.regrasp:
            row["support_speed_estimator"] = args.support_speed
            row["regrasp_attempts"] = int(attempts[i])
            row["strict_served"] = (row["quality_served"] and row["drive_peak_tilt_deg"] <= 5
                                    and row["drive_min_height_cm"] >= 10)
        ep["result"] = row
        temp = args.out/f"env{i}.partial"
        target = args.out/f"env{i}.pt"
        torch.save(ep, temp)
        temp.rename(target)
        rows.append(row)
    (args.out/"results.json").write_text(json.dumps(rows, indent=2))
    if policy:
        policy.send(dict(rows=rows, counts=dict(eligible=sum(r["eligible"] for r in rows), recovered=sum(r["recovered"] for r in rows))))
        policy.close()
        env.close()
        return
    print("RESULT", sum(r["placed_on_B"] for r in rows), "/", n, flush=True)
    env.close()


try:
    run()
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
os._exit(0)
