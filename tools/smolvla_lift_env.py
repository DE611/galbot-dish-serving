"""One first-episode batch for the local visual-policy learner (in Isaac's venv)."""
import argparse
import hashlib
import math
import os
from multiprocessing.connection import Connection
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--fd", type=int, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--num_envs", type=int, required=True)
parser.add_argument("--recovery-dir", type=Path)
parser.add_argument("--limit", type=int)
parser.add_argument("--first-grasp-trace", type=Path)
parser.add_argument("--score-serving", action="store_true")
parser.add_argument("--scene-metrics", action="store_true")
parser.add_argument("--failure-bank", type=Path)
parser.add_argument("--save-bank", action="store_true")
parser.add_argument("--expert-check", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app
import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from galbot_plate.lift_camera import configure_lift_camera, lift_inputs
from galbot_plate.mdp import food
from galbot_plate.plate_env_cfg import configure_experiment


def main():
    task = "Galbot-Plate-F0-v0"
    cfg = parse_env_cfg(task, num_envs=args.num_envs)
    cfg.seed = args.seed
    configure_experiment(cfg, "potential", 0.99, "tcp")
    configure_lift_camera(cfg)
    env = gym.make(task, cfg=cfg).unwrapped
    env.reset()
    for _ in range(8):
        env.sim.render()
    robot = env.scene["robot"]
    initial = torch.cat([robot.data.joint_pos, env.scene["plate"].data.root_pose_w,
                         food.goal_pos_w(env)], dim=-1)
    layout = hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest()
    seen = {key: torch.zeros(args.num_envs, device=env.device, dtype=torch.bool)
            for key in ("grasped", "lifted", "served")}
    alive = torch.ones_like(seen["lifted"])
    if args.scene_metrics:
        first_close = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        rim_at_close = torch.zeros_like(first_close, dtype=torch.float)
        contact_run = torch.zeros_like(first_close)
        max_contact = torch.zeros_like(first_close)
        lift_run = torch.zeros_like(first_close)
        max_lift = torch.zeros_like(first_close)
        prev_closed = torch.zeros_like(alive)
        closing_step = torch.full_like(first_close, -1)
        closing_dist = torch.zeros_like(rim_at_close)
        linked_step = torch.full_like(first_close, -1)
        linked_touch = torch.full_like(first_close, -1)
        linked_dist = torch.zeros_like(rim_at_close)
        min_stable_steps = math.ceil(0.30 / env.step_dt)
    if args.first_grasp_trace:
        from first_grasp_trace import FirstGraspTrace
        trace = FirstGraspTrace(env)
    if args.score_serving:
        from serving_scores import ServingScores
        plate = env.scene["plate"].data
        goal = food.goal_pos_w(env).clone()
        goal_xy = env.command_manager.get_command("plate_goal")[:, :2].clone()
        score = ServingScores(plate.root_pos_w, goal, env.step_dt)
        offset = goal.new_tensor([0, food.RIM_R, food.RIM_Z])
    steps = 0
    with Connection(args.fd) as pipe:
        if args.recovery_dir:
            from collect_lift_recovery import collect
            collect(env, pipe, args.recovery_dir, args.seed, args.limit, layout)
            env.close()
            return
        if args.failure_bank:
            from lift_failure_replay import failure_prefix
            initial_quat = env.scene["ee_frame"].data.target_quat_w[:, 0].clone()
            eligible, takeover_dist, prev_closed, matched = failure_prefix(
                env, pipe, args.failure_bank, args.save_bank, layout, args.seed)
            from lift_recovery_stages import RecoveryStages
            stages = RecoveryStages(env)
            if args.expert_check:
                from collect_lift_recovery import collect
                collect(env, pipe, None, args.seed, 0, layout, initial_ids=eligible, initial_quat=initial_quat, stages=stages)
                env.close()
                return
            alive &= eligible
        while alive.any() and (not args.failure_bank or steps < 296):
            rgb, state = lift_inputs(env)
            if args.score_serving:
                state = torch.cat((state, goal_xy), dim=1)
            pipe.send((rgb.cpu().numpy(), state.cpu().numpy(), alive.cpu().numpy()))
            chunk = torch.as_tensor(pipe.recv(), device=env.device)
            total = torch.zeros(args.num_envs, device=env.device)
            for index, action in enumerate(chunk.transpose(0, 1)):
                if args.score_serving:
                    tcp = env.scene["ee_frame"].data.target_pos_w[:, 0]
                    touch = food.finger_contact(env)
                    score.observe(steps, alive, tcp - plate.root_pos_w - offset, touch.all(-1), touch.any(-1),
                                  plate.root_pos_w[:, 2] - env.scene.env_origins[:, 2] - food.TABLE_Z,
                                  (goal[:, :2] - plate.root_pos_w[:, :2]).norm(dim=1), food.plate_normal_z(env))
                if args.scene_metrics:
                    closing = (first_close < 0) & (action[:, -1] < 0) & alive
                    tcp = env.scene["ee_frame"].data.target_pos_w[:, 0]
                    distance = (tcp - food.rim_point(env)[0]).norm(dim=1)
                    closed = action[:, -1] < 0
                    new_close = alive & closed & ~prev_closed
                    closing_step = torch.where(new_close, steps, closing_step)
                    closing_dist = torch.where(new_close, distance, closing_dist)
                    prev_closed = closed
                    first_close[closing] = steps
                    rim_at_close[closing] = distance[closing]
                if args.first_grasp_trace:
                    trace.before(action, alive)
                _, reward, term, trunc, _ = env.step(action.clamp(-1, 1))
                if args.first_grasp_trace:
                    trace.after(alive & ~(term | trunc))
                if args.score_serving:
                    score.finish(steps, alive & env.termination_manager.get_term("served"))
                signals = food._bufs(env)
                if args.scene_metrics:
                    linked = alive & closed & (closing_step >= 0) & (linked_step < 0) & signals["grasped"]
                    linked_step[linked] = closing_step[linked]
                    linked_dist[linked] = closing_dist[linked]
                    linked_touch[linked] = steps
                    contact_run = torch.where(alive & signals["grasped"], contact_run + 1, 0)
                    lift_run = torch.where(alive & signals["lifted"], lift_run + 1, 0)
                    max_contact = torch.maximum(contact_run, max_contact)
                    max_lift = torch.maximum(lift_run, max_lift)
                if args.failure_bank:
                    stages.update(steps, action, alive & ~(term | trunc), signals)
                first_lift = signals["lifted"] & ~seen["lifted"]
                total += 0.99 ** index * alive * (reward + first_lift.float())
                for key in seen:
                    seen[key] |= alive & signals[key]
                alive &= ~(term | trunc)
                steps += 1
                if not alive.any():
                    break
            if steps % 200 == 0:
                print(f"[rollout] {steps} steps, {int(alive.sum())} active, {int(seen['lifted'].sum())} lifted", flush=True)
            pipe.send(total.cpu().numpy())
        result = dict(layout=layout, episodes=args.num_envs, steps=steps,
                      **{k: int(v.sum()) for k, v in seen.items()})
        if args.scene_metrics:
            result["stable_lift"] = int((max_lift >= min_stable_steps).sum())
            result["step_dt"] = env.step_dt
            result["scenes"] = [dict(env_id=i, stable=bool(hold >= min_stable_steps),
                                     first_close_step=close if close >= 0 else None,
                                     rim_at_close_mm=1000 * dist if close >= 0 else None,
                                     max_contact_steps=contact, max_lift_steps=hold)
                                for i, (close, dist, contact, hold) in enumerate(zip(
                                    first_close.tolist(), rim_at_close.tolist(), max_contact.tolist(), max_lift.tolist()))]
            for i, row in enumerate(result["scenes"]):
                row.update(contact_close_step=int(linked_step[i]) if linked_step[i] >= 0 else None,
                           contact_close_mm=float(linked_dist[i])*1000 if linked_step[i] >= 0 else None,
                           contact_after_steps=int(linked_touch[i]-linked_step[i]) if linked_step[i] >= 0 else None)
            if args.failure_bank:
                stage_rows = stages.rows()
                for i, row in enumerate(result["scenes"]):
                    row["recovery_stages"] = stage_rows[i]
                    row.update(eligible=bool(eligible[i]), replay_matched=bool(matched[i]),
                               switch_distance_mm=float(takeover_dist[i]) * 1000)
                result["episodes"] = int(eligible.sum())
        if args.score_serving:
            stage_steps = {**score.times, "level_near_goal": score.level_near_goal_step()}
            stage_steps.update({f"stable_lift_{cm}cm": times for cm, times in score.high_lift_steps.items()})
            result["peak_held_height_m"] = score.peak_held_height.tolist()
            result["goal_entry_height_m"] = [h if t >= 0 else None for h,t in
                                              zip(score.goal_entry_height.tolist(), score.times["near_goal"].tolist())]
            result["carry_samples"] = score.carry_samples.tolist()
            result["level_carry_samples"] = score.level_samples.tolist()
            result["stage_counts"] = {k: int((times >= 0).sum()) for k, times in stage_steps.items()}
            result["stage_percent"] = {k: 100 * v / env.num_envs for k, v in result["stage_counts"].items()}
            result["stage_steps"] = {k: v.tolist() for k, v in stage_steps.items()}
        if args.first_grasp_trace:
            trace.save(args.first_grasp_trace)
        pipe.send(result)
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
