"""Collect first-episode F0 RGB demonstrations through the environment's served termination."""
import argparse
import json
import os
import sys
from multiprocessing.connection import Connection
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--fd", type=int, help="Collect a correction from an acting serving policy over this pipe")
parser.add_argument("--batches", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab.utils.math import compute_pose_error, subtract_frame_transforms
from isaaclab_tasks.utils import parse_env_cfg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from galbot_plate.lift_camera import configure_lift_camera, lift_inputs
from galbot_plate.mdp import food
from galbot_plate.plate_env_cfg import configure_experiment
from serving_scores import ServingScores, STAGES

PHASES = ("approach", "descend", "grasp", "lift", "carry", "lower", "release")


def collect(env, seed, pipe=None):
    env.reset(seed=seed)
    for _ in range(8):
        env.sim.render()
    n, dev = env.num_envs, env.device
    robot, plate = env.scene["robot"], env.scene["plate"].data
    ee = env.scene["ee_frame"].data
    quat = ee.target_quat_w[:, 0].clone()
    origin = env.scene.env_origins
    goal = food.goal_pos_w(env).clone()
    goal_xy = env.command_manager.get_command("plate_goal")[:, :2].clone()
    start = plate.root_pos_w.clone()
    tcp_start = ee.target_pos_w[:, 0].clone()
    offset = torch.tensor([0., food.RIM_R, food.RIM_Z], device=dev)
    up = torch.tensor([0., 0., 0.12], device=dev)
    phase = torch.zeros(n, dtype=torch.long, device=dev)
    alive = torch.ones_like(phase, dtype=torch.bool)
    length = torch.zeros_like(phase)
    touch_run = torch.zeros_like(phase)
    locked = start + offset
    scale = torch.as_tensor(env.cfg.actions.arm.scale, device=dev)
    scores = ServingScores(start, goal, env.step_dt)
    close_step = torch.full_like(phase, -1)
    close_dist = torch.zeros(n, device=dev)
    move_at_close = torch.zeros(n, 2, device=dev)
    history = {k: [] for k in ("rgb", "state", "action", "phase", "tcp_xyz", "plate_xyz", "normal_z", "contact")}
    # In correction mode, only the expert suffix is written. The prefix is executed live.
    takeover = torch.full_like(phase, -1)
    suffix_end = torch.full_like(phase, -1)
    prior_close = torch.zeros_like(alive)
    lift_peak = torch.zeros(n, device=dev)
    takeover_xy = torch.zeros_like(lift_peak)
    takeover_gap = torch.zeros_like(lift_peak)
    policy_chunk = None
    for step in range(env.max_episode_length):
        if step % 100 == 0:
            print(f"[progress] seed {seed}, step {step}, {int(alive.sum())} active", flush=True)
        tcp = ee.target_pos_w[:, 0]
        rim = plate.root_pos_w + offset
        error = tcp - rim
        dist = error.norm(dim=1)
        contact = food.finger_contact(env)
        height = plate.root_pos_w[:, 2] - origin[:, 2] - food.TABLE_Z
        goal_error = (plate.root_pos_w[:, :2] - goal[:, :2]).norm(dim=1)
        nz = food.plate_normal_z(env)
        hold = contact.all(-1)
        scores.observe(step, alive, error, hold, contact.any(-1), height, goal_error, nz)
        rgb, joints = lift_inputs(env)
        state = torch.cat((joints, goal_xy), dim=1)
        if pipe is not None:
            if step % 8 == 0:
                if policy_chunk is not None:
                    pipe.send(torch.zeros(n).numpy())
                policy_chunk = None
                if step < 192 and (alive & (takeover < 0) & ~prior_close).any():
                    pipe.send((rgb.cpu().numpy(), state.cpu().numpy(), alive.cpu().numpy()))
                    policy_chunk = torch.as_tensor(pipe.recv(), device=dev)
            xy_error = error[:, :2].norm(dim=1)
            opened = joints[:, 7:9].amin(dim=1) >= 0.0096
            missed = ((tcp_start[:, 2] - tcp[:, 2] >= 0.02) & (error[:, 2] <= 0.12)
                      & (xy_error >= 0.012) & opened & ~contact.any(dim=1))
            trigger = alive & ~prior_close & (takeover < 0) & missed & (step < 192)
            takeover[trigger] = step
            takeover_xy[trigger] = xy_error[trigger]
            takeover_gap[trigger] = joints[trigger, 7:9].amin(dim=1)
            # Reset the expert phase when control transfers from the policy.
            phase[trigger] = 0
            touch_run[trigger] = 0
        high = rim + up
        phase[(phase == 0) & ((tcp - high).norm(dim=1) < 0.004)] = 1
        closing = alive & (phase == 1) & (dist <= 0.0015)
        close_step[closing] = step
        close_dist[closing] = dist[closing]
        move_at_close[closing] = (tcp - tcp_start)[closing, :2]
        locked[closing] = rim[closing]
        phase[closing] = 2
        touch_run = torch.where((phase == 2) & hold, touch_run + 1, 0)
        phase[(phase == 2) & (touch_run >= 24)] = 3
        phase[(phase == 3) & (scores.times["stable_lift"] >= 0) & (height > 0.075)] = 4
        phase[(phase == 4) & hold & (goal_error < 0.009)] = 5
        phase[(phase == 5) & hold & (goal_error < 0.02) & (height < 0.009)] = 6

        # Correct plate-center error during carry so that a small grasp offset
        # does not become a placement error. Keep a fixed target after release.
        goal_rim = goal + offset
        carry = goal_rim + up
        carry[:, :2] = tcp[:, :2] + goal[:, :2] - plate.root_pos_w[:, :2]
        lower = carry.clone()
        lower[:, 2] = goal_rim[:, 2]
        targets = torch.stack((high, rim, locked, locked + up, carry, lower, goal_rim + up), dim=1)
        target = targets[torch.arange(n, device=dev), phase]
        # Limit look-ahead in metres; the identical feedback law applies across layouts.
        cap = torch.tensor([0.022, 0.016, 0.010, 0.015, 0.026, 0.016, 0.010], device=dev)[phase]
        shift = target - tcp
        target = tcp + shift * (cap / shift.norm(dim=1).clamp_min(1e-6)).clamp_max(1)[:, None]
        rp, rq = robot.data.root_pos_w, robot.data.root_quat_w
        pos_b, quat_b = subtract_frame_transforms(rp, rq, tcp, ee.target_quat_w[:, 0])
        target_b, target_q = subtract_frame_transforms(rp, rq, target, quat)
        delta = compute_pose_error(pos_b, quat_b, target_b, target_q)
        grip = torch.where((phase >= 2) & (phase < 6), -1., 1.)
        action = torch.cat((torch.cat(delta, dim=-1) / scale, grip[:, None]), dim=1).clamp(-1, 1)
        if pipe is not None:
            pending = takeover < 0
            if policy_chunk is not None:
                action = torch.where(pending[:, None], policy_chunk[:, step % 8], action)
            prior_close |= (pending & ((action[:, -1] < 0) | hold))
            in_suffix = alive & ~pending & (suffix_end < 0)
            lift_peak = torch.where(in_suffix, torch.maximum(lift_peak, height), lift_peak)
            # Include the full 0.30 s at 10 cm in the recorded expert suffix.
            complete = in_suffix & (phase == 4) & (scores.high_lift_steps[10] >= 0) & (step > scores.high_lift_steps[10])
            suffix_end[complete] = step
            if (step >= 192 or (prior_close | ~pending | ~alive).all()) and not (in_suffix & ~complete).any():
                break
        values = (rgb, state, action, phase, tcp - origin,
                  plate.root_pos_w - origin, nz, contact)
        for key, value in zip(history, values):
            history[key].append(value.detach().to("cpu", copy=True))
        _, _, term, trunc, _ = env.step(action)
        length += alive.long()
        scores.finish(step, alive & env.termination_manager.get_term("served"))
        alive &= ~(term | trunc)
        if not alive.any():
            break

    if pipe is not None:
        if policy_chunk is not None:
            pipe.send(torch.zeros(n).numpy())
        rows = []
        for i, (begin, end) in enumerate(zip(takeover.tolist(), suffix_end.tolist())):
            row = dict(seed=seed, env_id=i, takeover_step=begin, end_step=end,
                       initial_xy_mm=float(takeover_xy[i])*1000, initial_finger_min_m=float(takeover_gap[i]),
                       lift_peak_m=float(lift_peak[i]))
            if end > begin >= 0:
                episode = {key: torch.stack([v[i] for v in series[begin:end]]) for key, series in history.items()}
                episode.update(row, dt=env.step_dt, instruction="Move the empty plate to the target and set it down.")
                dest = args.out / f"seed{seed}_env{i}.pt"
                temp = dest.with_suffix(".partial")
                torch.save(episode, temp)
                os.link(temp, dest)
                temp.unlink()
            rows.append(row)
        with (args.out / f"batch_{seed}.json").open("x") as f:
            json.dump(rows, f)
        pipe.send(dict(attempted=n, takeover=int((takeover>=0).sum()), saved=int((suffix_end>=0).sum())))
        return

    level_arrival = scores.level_near_goal_step().tolist()
    rows = []
    for i in range(n):
        end = int(length[i])
        times = {k: int(v[i]) for k, v in scores.times.items()}
        served = times["served"] >= 0
        row = dict(seed=seed, env_id=i, frames=end, events=times,
                   level_near_goal_step=level_arrival[i], carry_samples=int(scores.carry_samples[i]),
                   level_carry_samples=int(scores.level_samples[i]),
                   goal_xy_base=goal_xy[i].tolist(), plate_start=(start - origin)[i].tolist(),
                   required_xy=(start + offset - tcp_start)[i, :2].tolist(),
                   actual_xy_at_close=move_at_close[i].tolist(), close_step=int(close_step[i]),
                   close_distance_mm=float(close_dist[i])*1000 if close_step[i] >= 0 else None,
                   last_phase=int(history["phase"][end-1][i]),
                   max_carry_tilt_deg=float(scores.max_tilt[i]) if scores.carry_samples[i] else None)
        if served:
            episode = {key: torch.stack([frame[i] for frame in frames[:end]]) for key, frames in history.items()}
            episode.update(row, dt=env.step_dt, phases=PHASES, instruction="Move the empty plate to the target and set it down.")
            dest = args.out / f"seed{seed}_env{i}.pt"
            temp = dest.with_suffix(".partial")
            torch.save(episode, temp)
            os.link(temp, dest)
            temp.unlink()
        rows.append(row)
    with (args.out / f"batch_{seed}.json").open("x") as stream:
        json.dump(rows, stream)
    print(f"[serving] seed {seed}, attempts {n}, " + ", ".join(
        f"{stage}={sum(r['events'][stage] >= 0 for r in rows)}" for stage in STAGES), flush=True)


def main():
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = parse_env_cfg("Galbot-Plate-F0-v0", num_envs=args.num_envs)
    cfg.seed = args.seed
    configure_experiment(cfg, "potential", 0.99, "tcp")
    configure_lift_camera(cfg)
    env = gym.make("Galbot-Plate-F0-v0", cfg=cfg).unwrapped
    for seed in range(args.seed, args.seed + args.batches):
        if list(args.out.glob(f"seed{seed}_env*.pt")) or (args.out / f"batch_{seed}.json").exists():
            raise FileExistsError(f"Seed {seed} already exists in {args.out}")
        if args.fd is None:
            collect(env, seed)
        else:
            with Connection(args.fd) as pipe:
                collect(env, seed, pipe)
    env.close()


try:
    main()
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
os._exit(0)
