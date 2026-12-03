"""First-episode physical mobile-serving evaluation, with live two-camera recordings."""
import argparse
import math
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--fixed-rim", action="store_true")
p.add_argument("--hand-rim", action="store_true")
p.add_argument("--grasp-state", action="store_true")
p.add_argument("--approach-state", action="store_true")
p.add_argument("--intent-checkpoint", type=Path)
p.add_argument("--direct-before-close", action="store_true")
p.add_argument("--trace-policy", action="store_true")
p.add_argument("--collect-contact",action="store_true")
p.add_argument("--contact-policy",action="store_true")
p.add_argument("--gripper-policy",action="store_true")
p.add_argument("--carry-arm", type=Path)
p.add_argument("--carry-height-only", action="store_true")
p.add_argument("--learned-docking", action="store_true")
p.add_argument("--learned-placement", action="store_true")
p.add_argument("--collect-placement", action="store_true")
p.add_argument("--record-wrist-states", action="store_true")
p.add_argument("--grip-probe", type=int, choices=(0,1))
p.add_argument("--lift-stage-residual", action="store_true")
p.add_argument("--lift-trace", action="store_true")
p.add_argument("--final-command-residual", action="store_true")
p.add_argument("--final-noise-seed", type=int)
p.add_argument("--final-visual", type=Path)
p.add_argument("--final-weights", type=Path)
p.add_argument("--record-rl-approach", action="store_true", help="Record pre-action rim distances at table A for training rewards")
p.add_argument("--food-stage", choices=("F0","F1"), default="F0")
p.add_argument("--no-video",action="store_true")
p.add_argument("--random-destination", action="store_true")
p.add_argument("--learned-wrist", action="store_true")
p.add_argument("--approach-geometry", action="store_true")
p.add_argument("--episode-seconds", type=float, default=40.)
p.add_argument("--rim-errors", action="store_true")
p.add_argument("--fd", type=int, required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--num_envs", type=int, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--name", required=True)
modes = p.add_mutually_exclusive_group()
modes.add_argument("--first-grasp-diagnostic", choices=("free-grip", "open-until-8mm", "open-until-8mm-stop-base"))
modes.add_argument("--hold-base-until-lift", action="store_true")
modes.add_argument("--carry-open-diagnostic", action="store_true")
modes.add_argument("--expert-prefix", type=Path)
modes.add_argument("--expert-replay", type=Path)
modes.add_argument("--placement-probe", type=Path)
p.add_argument("--expert-drive", action="store_true", help="Use expert base feedback after lift only in the diagnostic control")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
if args.expert_drive and not args.expert_prefix:
    p.error("--expert-drive requires --expert-prefix")
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
from isaaclab.utils.math import quat_apply_inverse
from isaaclab_tasks.utils import parse_env_cfg
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.serving_recording import ApproachTrace, ServingVideo
from scripts.lift_rl.artifacts import same_artifact
from scripts.controllers.rim_anchor import select_plate_anchor, anchor_target, grasp_features, initial_approach_delta
from scripts.controllers.approach_policy import approach_geometry
from scripts.controllers.grasp_intent import GoalSelector, controller_features, goal_pose, relative_pose, rotation_error_deg, selector_inputs
from galbot_plate.lift_camera import lift_inputs
from galbot_plate.mobile_env_cfg import DOCK_Y, dock_target_xy, docked, expert_route, mobile_cameras
from galbot_plate.mdp import food


def evaluate(pipe):
    suffix = "-RandomB" if args.random_destination else ""
    task = f"Galbot-Plate-Mobile-{args.food_stage}{suffix}-v0"
    cfg = parse_env_cfg(task, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.episode_length_s = args.episode_seconds
    mobile_cameras(cfg)
    if args.no_video:
        cfg.scene.overview=None
    env = gym.make(task, cfg=cfg).unwrapped
    env.reset(seed=args.seed)
    for _ in range(8):
        env.sim.render()
    robot = env.scene["robot"]
    chassis = robot.find_bodies("base_link")[0][0]
    plate = env.scene["plate"].data
    local_anchor = select_plate_anchor(plate.root_quat_w) if args.fixed_rim else None
    start_base = robot.data.body_link_pos_w[:, chassis].clone()
    start_plate = plate.root_pos_w.clone()
    goal = food.goal_pos_w(env).clone()
    origins = env.scene.env_origins
    dock_xy = dock_target_xy(env).clone()
    route_length = dock_xy.norm(dim=1)
    route_scale = route_length/abs(DOCK_Y)
    heading = dock_xy/route_length[:,None]
    table_xy = (env.scene["table_b"].data.root_pos_w-origins)[:,:2].clone() if args.random_destination else (
        dock_xy+dock_xy.new_tensor([.1,.26]))
    layout = torch.cat((robot.data.joint_pos, start_plate - origins, plate.root_quat_w, goal - origins), 1).cpu().tolist()
    n, dt = env.num_envs, env.step_dt
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    initial_food = food.food_active(env).bool().clone()
    initial_food_xyz = (env.scene["foods"].data.object_link_pos_w-origins[:,None]).clone()
    first_spill = torch.full((n,),-1,device=env.device,dtype=torch.long)
    length = torch.zeros_like(alive, dtype=torch.long)
    milestones = ("contact", "grasp", "lift4", "level_lift10", "halfway", "dock_with_plate", "env_served", "strict_served")
    times = {key: torch.full_like(length, -1) for key in milestones}
    runs = {key: torch.zeros_like(length) for key in ("grasp", "lift4", "level_lift10")}
    good_carry = torch.zeros_like(alive)
    peak_held = torch.zeros_like(alive, dtype=torch.float)
    peak_base = torch.zeros_like(peak_held)
    pregrasp_base = torch.zeros_like(peak_base)
    closest = torch.full_like(peak_held, float("inf"))
    ends = torch.zeros_like(length)
    high_run = torch.zeros_like(length)
    release_step = torch.full_like(length, -1)
    gate_peak_xy = torch.zeros_like(peak_base)
    first_base_dock = torch.full_like(length, -1)
    carry_open_run = torch.zeros_like(length)
    missed_run = torch.zeros_like(length)
    first_missed_step = torch.full_like(length, -1)
    first_close_step = torch.full_like(length, -1)
    first_close_error = torch.full_like(peak_base, float("nan"))
    first_anchor_error = torch.full_like(peak_base, float("nan"))
    initial_wrist = env.scene["ee_frame"].data.target_quat_w[:, 0].clone()
    first_direct_error = torch.full_like(peak_base, float("nan"))
    first_wrist_deg = torch.full_like(peak_base, float("nan"))
    previous_contact_run = torch.zeros_like(length)
    video = None if args.no_video else ServingVideo(dt)
    if args.grip_probe is not None:
        # Balanced complementary assignments with a separate RNG. Neither arm changes the pre-trigger policy.
        order = np.random.default_rng(520000+args.seed).permutation(n)
        probe_hold = torch.as_tensor((order%2)==args.grip_probe,device=env.device)
        probe_at = torch.full_like(length,-1)
        probe_changes = torch.zeros_like(length)
        probe_snapshots = []
        probe_commands = []
        probe_masses = env.scene["plate"].root_physx_view.get_masses().cpu()
        probe_inertias = env.scene["plate"].root_physx_view.get_inertias().cpu()
    lift_history = []
    rl_distances = []
    step = 0
    trace_actions = bool(args.first_grasp_diagnostic or args.trace_policy)
    if trace_actions:
        reached_grasp_point = torch.zeros_like(alive)
        approach_trace = ApproachTrace()
        yaw_joint = robot.find_joints("base_turn")[0][0]
        start_yaw = robot.data.joint_pos[:, yaw_joint].clone()
    if args.collect_contact:
        from contact_teacher import ContactTeacher
        contact_teacher = ContactTeacher(env.scene["ee_frame"].data.target_pos_w[:,0]-origins, start_plate[:,2]-origins[:,2])
    last_height = start_plate[:,2]-origins[:,2]
    last_grip = torch.zeros_like(last_height)
    if args.record_wrist_states:
        wrist_samples = []
        previous_sample = torch.full_like(length,-100)
        sample_count = torch.zeros_like(length)
    if args.carry_arm:
        from scripts.controllers.carry_arm import CarryArm, CHANNELS, features
        carry_channels = CHANNELS[:1] if args.carry_height_only else CHANNELS
        carry_arm = CarryArm().to(env.device).eval().requires_grad_(False)
        carry_checkpoint = torch.load(args.carry_arm, weights_only=True, map_location="cpu", mmap=True)
        carry_arm.load_state_dict(carry_checkpoint["carry_arm"])
        if args.learned_docking:
            from scripts.controllers.docking_policy import DockingPolicy, docking_state
            docking_policy = DockingPolicy().to(env.device).eval().requires_grad_(False)
            docking_policy.load_state_dict(carry_checkpoint["docking_policy"])
        if args.learned_placement or args.collect_placement:
            from isaaclab.utils.math import quat_mul, quat_conjugate, axis_angle_from_quat
            from scripts.controllers.placement_policy import PlacementPolicy, placement_input
            placing = torch.zeros_like(alive)
            placement_phase = torch.zeros_like(length)
            anchor_wrist = initial_wrist.clone()
            anchor_z = torch.zeros_like(last_height)
            if args.collect_placement:
                from placement_teacher import correct as place_command
            else:
                placement = PlacementPolicy().to(env.device).eval().requires_grad_(False)
                placement.load_state_dict(carry_checkpoint["placement_policy"])
                place_command = placement.commands
        if args.learned_wrist:
            from scripts.controllers.wrist_response import WristResponse
            wrist_model = WristResponse().to(env.device).eval()
            wrist_model.load_state_dict(carry_checkpoint["wrist_response"])
            pulse_start = torch.full_like(length,-10)
            pulse_command = start_plate.new_zeros(n,2)
        if args.final_command_residual:
            from scripts.controllers.serving_residual import FinalServingResidual
            head_type = FinalServingResidual
            site = "final-command"
            if args.lift_stage_residual:
                from scripts.controllers.lift_residual import LiftResidual
                head_type = LiftResidual
                site = "grasp-to-lift"
                previous_normal = None
                active_history = []
                outside_change = torch.zeros((),device=env.device)
                lift_command_counts = torch.zeros(4,dtype=torch.long,device=env.device)
            # Preserve simulator RNG even when constructing a zero-initialized nn.Linear.
            with torch.random.fork_rng(devices=[]):
                final_head = head_type().to(env.device).eval().requires_grad_(False)
            if args.final_weights:
                fitted = torch.load(args.final_weights, map_location="cpu", weights_only=True)
                if fitted["site"] != site or not same_artifact(fitted["base"], args.carry_arm):
                    raise ValueError("Residual belongs to a different base or intervention site")
                if not same_artifact(fitted.get("visual"), args.final_visual):
                    raise ValueError("Residual was fitted for a different visual policy")
                final_head.load_state_dict(fitted["actor"])
            final_rng = (torch.Generator(device=env.device).manual_seed(args.final_noise_seed)
                         if args.final_noise_seed is not None else None)
            final_norm = {k:carry_checkpoint["contact_head"][k].to(env.device) for k in ("mean","scale")}
            final_trace = []
            final_max_change = torch.zeros((), device=env.device)
        del carry_checkpoint

    def contact_features():
        tcp = env.scene["ee_frame"].data.target_pos_w[:,0]-origins
        xyz = plate.root_pos_w-origins
        touch = food.finger_contact(env)
        streak = torch.where(touch.all(1),previous_contact_run+1,0)
        return torch.cat((xyz + xyz.new_tensor([0.,food.RIM_R,food.RIM_Z])-tcp, tcp[:,2:3],xyz[:,2:3],
                          (1-food.plate_normal_z(env))[:,None],robot.data.joint_pos[:,finger_ids],touch.float(),
                          streak.clamp(max=48)[:,None]/24,((xyz[:,2]-last_height)/dt)[:,None],last_grip[:,None],
                          (robot.data.body_link_pos_w[:,chassis]-start_base)[:,:2]),dim=1)
    if args.intent_checkpoint:
        selector = GoalSelector().to(env.device)
        selector.load_state_dict(torch.load(args.intent_checkpoint, map_location="cpu", weights_only=True, mmap=True)["selector"])
        selector.eval().requires_grad_(False)
        ee = env.scene["ee_frame"].data
        finger_ids = robot.find_joints("left_gripper_.*_joint", preserve_order=True)[0]
        hidden = None
        mode = torch.full_like(length, -1)
        offset = torch.zeros_like(start_plate)
        axes = start_plate.new_zeros((n, 6))
        used_retry = torch.zeros_like(alive)
        close_mode = torch.full_like(length, -1)
        selected_mm = torch.full_like(peak_base, float("nan"))
        selected_deg = torch.full_like(peak_base, float("nan"))

    def update_intent(previous_grip):
        nonlocal hidden, mode, offset, axes
        x = selector_inputs(plate.root_pos_w-origins, ee.target_pos_w[:, 0]-origins, ee.target_quat_w[:, 0],
                            plate.root_quat_w, robot.data.joint_pos[:, finger_ids], food.finger_contact(env), previous_grip)
        logits, hidden = selector(x[:, None], hidden)
        current = logits[:, 0].argmax(-1)
        if args.first_grasp_diagnostic:
            current = torch.zeros_like(current)
        elif args.direct_before_close:
            current = torch.where(first_close_step < 0, 0, current)
        changed = (mode != current)[:, None]
        new_offset, new_axes = goal_pose(current, plate.root_quat_w, initial_wrist)
        offset = torch.where(changed, new_offset, offset)
        axes = torch.where(changed, new_axes, axes)
        mode = current
        used_retry.logical_or_(alive & (mode == 1))

    def selected_pose():
        return relative_pose(plate.root_pos_w-origins, ee.target_pos_w[:, 0]-origins, ee.target_quat_w[:, 0], offset, axes)

    if args.intent_checkpoint:
        update_intent(torch.zeros_like(peak_base))

    def mark(key, condition):
        times[key][alive & condition & (times[key] < 0)] = step

    def predict(mask):
        rgb, joints = lift_inputs(env)
        pos = robot.data.body_link_pos_w[:, chassis]
        quat = robot.data.body_link_quat_w[:, chassis]
        twist = robot.data.body_link_vel_w[:, chassis][:, [0, 1, 5]]
        state = torch.cat((joints, quat_apply_inverse(quat, goal-pos), twist), dim=1)
        obs = (rgb, state)
        if args.intent_checkpoint:
            contact = food.finger_contact(env)
            streak = torch.where(contact.all(dim=1), previous_contact_run + 1, 0)
            obs += (controller_features(selected_pose(), contact, streak, plate.root_pos_w[:, 2]-origins[:, 2]),)
        if args.rim_errors or args.hand_rim:
            point = plate.root_pos_w-origins
            if args.fixed_rim:
                point = anchor_target(point, plate.root_quat_w, local_anchor)
            obs += (env.scene["ee_frame"].data.target_pos_w[:, 0]-origins, point)
        if args.hand_rim:
            obs += (env.scene["ee_frame"].data.target_quat_w[:, 0],)
        if args.grasp_state:
            contact = food.finger_contact(env)
            streak = torch.where(contact.all(dim=1), previous_contact_run + 1, 0)
            extras = grasp_features(env.scene["ee_frame"].data.target_quat_w[:, 0],
                                    plate.root_quat_w, local_anchor, contact, streak,
                                    plate.root_pos_w[:, 2]-origins[:, 2]-food.TABLE_Z)
            obs += (extras,)
        if args.approach_state:
            approach_delta = initial_approach_delta(env.scene["ee_frame"].data.target_quat_w[:, 0],
                                            plate.root_pos_w-origins, env.scene["ee_frame"].data.target_pos_w[:, 0]-origins)
            obs += (approach_delta,)
        if args.approach_geometry:
            center_to_hand = plate.root_pos_w - ee.target_pos_w[:, 0]
            direct = center_to_hand + center_to_hand.new_tensor([0., food.RIM_R, food.RIM_Z])
            obs += (approach_geometry(direct, center_to_hand + offset),)
        if args.contact_policy:
            obs += (contact_features(),)
        if args.gripper_policy:
            obs += (goal - plate.root_pos_w,)
        pipe.send(tuple(t[mask].cpu().numpy() for t in obs))
        return torch.as_tensor(pipe.recv(), device=env.device)

    directory = args.expert_prefix or args.expert_replay or args.placement_probe
    if directory:
        episodes = [torch.load(directory / f"env{i}.pt", weights_only=True, mmap=True) for i in range(n)]
        if len(list(directory.glob("env*.pt"))) != n or any(
            (ep["seed"], ep["env_id"]) != (args.seed, i) for i, ep in enumerate(episodes)
        ):
            raise ValueError("Expert episodes do not match the evaluation scene layout")
        lengths = torch.tensor([len(ep["action"]) for ep in episodes], device=env.device)
        def pad(key):
            return torch.nn.utils.rnn.pad_sequence([ep[key] for ep in episodes]).to(env.device)
        expert_actions, expert_tcp, expert_plate = (pad(k) for k in ("action", "tcp_xyz", "plate_xyz"))
        if args.placement_probe:
            # Never replay a destination opening. Hand over by the first recorded release even
            # if replay drift prevented a lane from reaching the intended live start state.
            release_deadline = length.new_tensor([int(torch.where(ep["phase"] == 7)[0][0]) for ep in episodes])
            placement_ready = torch.zeros_like(alive)
            placement_xy = torch.zeros_like(peak_held)
        prefix_error = torch.zeros_like(peak_held)
        first_loss = torch.full_like(length, -1)
        loss_components = torch.zeros(n, 3, dtype=torch.bool, device=env.device)
        uninterrupted_progress = torch.zeros_like(peak_held)
        handoff_height = torch.zeros_like(peak_held)
        handoff_tilt = torch.zeros_like(peak_held)
        policy_actions = None
        next_query = torch.full_like(length, -1)
        lanes = torch.arange(n, device=env.device)
        if args.expert_drive:
            duration = peak_base.new_tensor([ep["path_duration_s"] for ep in episodes])
            turn = peak_base.new_tensor([ep["peak_yaw_deg"] for ep in episodes]).deg2rad()
            curved = turn != 0

    while alive.any():
        if directory and not args.placement_probe:
            # Rows past their expert trajectory already terminated or belong to the policy.
            actions = expert_actions[min(step, len(expert_actions)-1)].clone().unsqueeze(0)
        else:
            actions = predict(slice(None)).transpose(0, 1)
        for chunk_index, action in enumerate(actions):
            if args.carry_arm:
                upstream, delegated = action[:, :10], action[:, 10].bool()
                gate_input, arm_input = features(contact_features(), ee.target_quat_w[:, 0], plate.root_quat_w,
                                                 robot.data.body_link_vel_w[:, chassis][:, [0, 1, 5]], goal-plate.root_pos_w)
                selected = delegated & (carry_arm.gate(gate_input) >= 0)
                predicted = carry_arm.commands(arm_input)
                action = upstream.clone()
                action[:, carry_channels] = torch.where(selected[:, None], predicted[:, :len(carry_channels)], upstream[:, carry_channels])
                if args.trace_policy:
                    approach_trace.record(carry_input=torch.cat((gate_input, arm_input), 1),
                                          carry_selected=selected, carry_upstream=upstream)
            base = robot.data.body_link_pos_w[:, chassis]
            delta_base = base - start_base
            if args.learned_docking:
                dock_input = docking_state(delta_base, robot.data.body_link_quat_w[:, chassis],
                                           robot.data.body_link_vel_w[:, chassis][:, [0, 1, 5]], dock_xy[:,1],dock_xy[:,0])
                use_drive = docking_policy.selected(dock_input)
                action[:, 7:10] = torch.where(use_drive[:, None], docking_policy.commands(dock_input), action[:, 7:10])
                if args.trace_policy:
                    approach_trace.record(dock_input=dock_input, dock_selected=use_drive)
            policy_request = action
            if args.learned_placement or args.collect_placement:
                tcp_now = ee.target_pos_w[:,0]-origins
                wrist_now = ee.target_quat_w[:,0]
                contact_now = food.finger_contact(env)
                enter = alive & ~placing & docked(env) & contact_now.all(1)
                anchor_wrist[enter] = wrist_now[enter]
                anchor_z[enter] = tcp_now[enter,2]
                placing |= enter
                enabled = placing & alive
                wrist_delta = axis_angle_from_quat(quat_mul(anchor_wrist,quat_conjugate(wrist_now)))
                place_x = placement_input((goal-plate.root_pos_w)[:,:2],plate.root_pos_w[:,2]-origins[:,2],
                                          tcp_now[:,2],anchor_z,wrist_delta,contact_now,placement_phase)
                next_phase, place_action = place_command(place_x)
                placement_phase = torch.where(enabled,next_phase,placement_phase)
                placed_action = action.clone()
                placed_action[:,:7] = torch.where(enabled[:,None],place_action,action[:,:7])
                if args.trace_policy:
                    approach_trace.record(place_x=place_x, place_phase=torch.where(enabled, placement_phase, -1),
                                          place_upstream=action)
                action = placed_action
                if args.learned_placement:
                    policy_request = action
            progress = (delta_base[:,:2]*heading).sum(1)
            plate_travel = (plate.root_pos_w[:, :2]-start_plate[:, :2]).norm(dim=1)
            z = plate.root_pos_w[:, 2] - origins[:, 2] - food.TABLE_Z
            nz = food.plate_normal_z(env)
            fingers = food.finger_contact(env)
            held = fingers.all(dim=1)
            at_a = delta_base[:, :2].norm(dim=1) < .08
            high = held & (z >= .10) & (nz >= math.cos(math.radians(5)))
            pregrasp_base = torch.where(alive & (times["grasp"] < 0), torch.maximum(pregrasp_base, progress), pregrasp_base)
            mark("contact", held)
            for key, condition, minimum in (("grasp", held, 24), ("lift4", held & (z >= .04), 15),
                                             ("level_lift10", high & at_a, 15)):
                runs[key] = torch.where(alive & condition, runs[key] + 1, 0)
                mark(key, runs[key] >= minimum)
            good_carry = high & (good_carry | (runs["level_lift10"] >= 15))
            if args.learned_wrist:
                supported = alive & held & (z>=.10) & (times["level_lift10"]>=0) & ~placing & (action[:,6]<0)
                # Cancel a pulse on loss of support. After each pulse allow five response steps.
                pulse_command = torch.where(supported[:,None],pulse_command,0.)
                begin = (supported & (step-pulse_start>=10) & (nz<=math.cos(math.radians(4.478))) &
                         (nz>=math.cos(math.radians(5.5))))
                if begin.any():
                    pulse_start[begin] = step
                    pulse_command[begin] = wrist_model.commands(arm_input[begin,5:8])
                residual = torch.where((step-pulse_start<5)[:,None],pulse_command,0.)
                if args.trace_policy:
                    approach_trace.record(wrist_upstream=action, wrist_begin=begin, wrist_residual=residual)
                action = action.clone()
                action[:,3:5] = (action[:,3:5]+residual).clamp(-1,1)
                policy_request = action
            if args.record_wrist_states:
                eligible = (alive & held & (times["level_lift10"]>=0) & (z>=.10) & ~placing &
                            (action[:,6]<0) & (nz<math.cos(math.radians(4.1))) &
                            (nz>math.cos(math.radians(5.5))) & (step-previous_sample>=16) & (sample_count<10))
                if eligible.any():
                    ids = eligible.nonzero().flatten()
                    foods = env.scene["foods"].data
                    wrist_samples.append(dict(step=step, lane=ids.cpu(), q=robot.data.joint_pos[ids].cpu(),
                        dq=robot.data.joint_vel[ids].cpu(), qtarget=robot.data.joint_pos_target[ids].cpu(),
                        vtarget=robot.data.joint_vel_target[ids].cpu(), plate=plate.root_state_w[ids].cpu(),
                        foods=foods.object_state_w[ids].cpu(), origin=origins[ids].cpu()))
                    previous_sample[ids]=step
                    sample_count[ids]+=1
            if directory:
                prefix = alive & (release_step < 0)
                if (prefix & (lengths <= step)).any():
                    raise RuntimeError(f"Live expert prefix exceeded recorded trajectory at step {step}")
                t = min(step, len(expert_tcp)-1)
                tcp_now = env.scene["ee_frame"].data.target_pos_w[:, 0] - origins
                error = torch.maximum((tcp_now-expert_tcp[t]).norm(dim=1),
                                      (plate.root_pos_w-origins-expert_plate[t]).norm(dim=1))
                prefix_error = torch.where(prefix, torch.maximum(prefix_error, error), prefix_error)
                if args.placement_probe:
                    xy = (plate.root_pos_w[:, :2] - goal[:, :2]).norm(dim=1)
                    ready = docked(env) & held & (xy < .02) & (z < .015) & (times["dock_with_plate"] >= 0)
                    switch = prefix & (ready | (step >= release_deadline))
                    placement_ready[switch] = ready[switch]
                    placement_xy[switch] = xy[switch]
                    handoff_height[switch] = z[switch]
                    release_step[switch] = step
                    action = torch.where((prefix & ~switch)[:, None], expert_actions[t], action)
                if args.expert_prefix:
                    switch = prefix & (runs["level_lift10"] >= 15)
                    release_step[switch] = step
                    next_query[switch] = step
                    handoff_height[switch] = z[switch]
                    handoff_tilt[switch] = nz[switch].clamp(-1, 1).acos().rad2deg()
                    active = alive & (release_step >= 0)
                    refresh = active & (next_query == step)
                    if refresh.any():
                        fresh = predict(refresh)
                        if policy_actions is None:
                            policy_actions = fresh.new_zeros((n, *fresh.shape[1:]))
                        policy_actions[refresh] = fresh
                        next_query[refresh] = step + fresh.shape[1]
                    if active.any():
                        indices = policy_actions.size(1) - (next_query[active]-step)
                        action[active] = policy_actions[lanes[active], indices]
                        if args.expert_drive:
                            quat = robot.data.body_link_quat_w[:, chassis]
                            command, _ = expert_route((step-release_step)*dt, duration, turn, curved, delta_base, quat)
                            action[active, 7:10] = command[active]
                    in_transit = active & (times["dock_with_plate"] < 0) & (first_loss < 0)
                    lost = in_transit & ~high
                    first_loss[lost] = step
                    loss_components[lost] = torch.stack((~held, z < .10, nz < math.cos(math.radians(5))), 1)[lost]
                    uninterrupted_progress = torch.where(in_transit & high, torch.maximum(uninterrupted_progress, progress), uninterrupted_progress)
            mark("halfway", good_carry & (progress >= .5*route_length) & (plate_travel >= .50*route_scale))
            parked = docked(env)
            first_base_dock[alive & parked & (first_base_dock < 0)] = step
            mark("dock_with_plate", good_carry & (times["halfway"] >= 0) & (progress > route_length-.05)
                 & (plate_travel > .85*route_scale) & parked)
            peak_held = torch.where(alive & held, torch.maximum(peak_held, z), peak_held)
            peak_base = torch.where(alive, torch.maximum(peak_base, progress), peak_base)
            tcp = env.scene["ee_frame"].data.target_pos_w[:, 0]
            rim_error = (tcp - food.rim_point(env)[0]).norm(dim=1)
            if args.record_rl_approach:
                rl_distances.append(torch.where(alive & at_a, rim_error, .15).detach().clone())
            closest = torch.where(alive, torch.minimum(closest, rim_error), closest)
            if video is not None:
                video.capture(step, env.scene, z, nz, progress)
            direct_target = plate.root_pos_w + tcp.new_tensor([0., food.RIM_R, food.RIM_Z])
            if trace_actions:
                to_goal = direct_target - tcp
                reached_grasp_point |= alive & (to_goal.norm(dim=1) <= .008)
                requested = policy_request if args.placement_probe or args.collect_placement else action
                if args.carry_open_diagnostic:
                    carrying = alive & (times["level_lift10"] >= 0) & (first_base_dock < 0)
                    carry_open_run = torch.where(carrying & (requested[:, 6] >= 0), carry_open_run + 1, 0)
                    action = requested.clone()
                    action[(carry_open_run > 0) & (carry_open_run < 3), 6] = -1.
                if args.collect_contact:
                    action, label = contact_teacher.apply(requested,tcp-origins,z,nz,
                                    torch.where(held,previous_contact_run+1,0),fingers,alive,dt)
                    approach_trace.record(teacher_label=label)
                if args.trace_policy:
                    approach_trace.record(contact_features=contact_features())
                if args.first_grasp_diagnostic in ("open-until-8mm", "open-until-8mm-stop-base"):
                    action = requested.clone()
                    action[alive & ~reached_grasp_point & (requested[:, 6] < 0), 6] = 1.0
                    if args.first_grasp_diagnostic == "open-until-8mm-stop-base":
                        action[:, 7:10] = 0.
                if args.final_command_residual:
                    approach_trace.record(pre_residual_action=action)
                approach_trace.record(
                    alive=alive, to_goal=to_goal, tcp=tcp-origins, base=delta_base,
                    base_yaw=robot.data.joint_pos[:, yaw_joint] - start_yaw,
                    rim_distance=rim_error, requested=requested,
                    fingers=robot.data.joint_pos[:, finger_ids], contact=fingers,
                    wrist_deg=rotation_error_deg(selected_pose()),
                )
            if args.final_command_residual:
                if args.lift_stage_residual:
                    normal_xy = arm_input[:,5:7]
                    normal_rate = (normal_xy-previous_normal)/dt if previous_normal is not None else torch.zeros_like(normal_xy)
                    previous_normal = normal_xy.clone()
                    in_phase = alive & (times["grasp"]>=0) & (times["level_lift10"]<0) & at_a & fingers.any(1)
                if chunk_index == 0:
                    if args.lift_stage_residual:
                        features_in = final_head.inputs(z,normal_xy,normal_rate,contact_features(),action,runs["level_lift10"])
                        chunk_active = in_phase.clone()
                        if final_rng is not None:
                            active_history.append(chunk_active.cpu())
                    else:
                        state = ((contact_features()-final_norm["mean"]) / final_norm["scale"]).clamp(-5,5)
                        features_in = torch.cat((state, action.clamp(-1,1)), dim=-1)
                    delta, latent = final_head.correction(features_in, final_rng)
                    if final_rng is not None:
                        final_trace.append((features_in.cpu(),latent.cpu(),final_head.distribution(features_in).log_prob(latent).cpu()))
                if args.lift_stage_residual:
                    use = in_phase & chunk_active
                    applied_delta = torch.where(use[:,None],delta,0.)
                else:
                    applied_delta = delta
                corrected = final_head.compose_command(action, applied_delta)
                if args.lift_stage_residual:
                    outside_change = torch.maximum(outside_change,torch.where(in_phase[:,None],0.,(corrected-action).abs()).max())
                    if final_rng is None:
                        would_open = use & (action[:,6]>=0)
                        lift_command_counts += torch.stack((use.sum(),would_open.sum(),
                            (would_open & (corrected[:,6]<0)).sum(),
                            (use & (action[:,2]<0) & (corrected[:,2]>0)).sum()))
                final_max_change = torch.maximum(final_max_change, (corrected-action).abs().max())
                action = corrected
            if args.grip_probe is not None:
                eligible = (alive & held & at_a & (times["grasp"]>=0) & (times["level_lift10"]<0)
                            & (first_spill<0) & (z<.04) & (last_grip<0) & (action[:,6]>=0))
                trigger = eligible & (probe_at<0)
                if trigger.any():
                    ids = trigger.nonzero().flatten()
                    probe_at[ids] = step
                    probe_snapshots.append(dict(ids=ids.cpu(),step=step,
                        q=robot.data.joint_pos[ids].cpu(),dq=robot.data.joint_vel[ids].cpu(),
                        qt=robot.data.joint_pos_target[ids].cpu(),vt=robot.data.joint_vel_target[ids].cpu(),
                        plate=plate.root_state_w[ids].cpu(), foods=env.scene["foods"].data.object_state_w[ids].cpu(),
                        active_food=initial_food[ids].cpu(), action=action[ids].cpu(),
                        mass=probe_masses[ids.cpu()], inertia=probe_inertias[ids.cpu()]))
                hold = alive & probe_hold & (probe_at>=0) & (step-probe_at<10) & at_a & (times["level_lift10"]<0)
                probe_changes += (hold & (action[:,6]>=0)).long()
                action = action.clone()
                action[hold,6] = -1.
                probe_commands.append(action.detach())
            if args.lift_trace:
                lift_history.append(torch.column_stack((alive, fingers, z, arm_input[:,5:7],nz,
                                                        delta_base[:,:2].norm(dim=1), action[:,2:7])).detach())
            closing = alive & (action[:, 6] < 0) & (first_close_step < 0)
            first_close_step[closing] = step
            first_close_error[closing] = rim_error[closing]
            first_direct_error[closing] = (tcp[closing] - direct_target[closing]).norm(dim=1)
            wrist = env.scene["ee_frame"].data.target_quat_w[:, 0]
            cosine = torch.nn.functional.cosine_similarity(wrist[closing], initial_wrist[closing])
            first_wrist_deg[closing] = 2 * cosine.abs().clamp(max=1).acos().rad2deg()
            if args.intent_checkpoint:
                pose = selected_pose()[closing]
                selected_mm[closing] = 1000 * pose[:, :3].norm(dim=1)
                selected_deg[closing] = rotation_error_deg(pose)
                close_mode[closing] = mode[closing]
            if args.fixed_rim:
                target = anchor_target(plate.root_pos_w, plate.root_quat_w, local_anchor)
                first_anchor_error[closing] = (target[closing]-tcp[closing]).norm(dim=-1)
            missed = (alive & (times["grasp"] < 0) & (action[:, 6] < 0) & (rim_error > .02)
                      & ~fingers.any(dim=1))
            missed_run = torch.where(missed, missed_run + 1, 0)
            first_missed_step[(first_missed_step < 0) & (missed_run >= 3)] = step
            if args.hold_base_until_lift:
                high_run = torch.where(alive & high, high_run + 1, 0)
                waiting = alive & (release_step < 0)
                gate_peak_xy = torch.where(waiting, torch.maximum(gate_peak_xy, delta_base[:, :2].norm(dim=1)), gate_peak_xy)
                release_step[waiting & (high_run >= 15)] = step
                # The latch opens on the 15th qualifying observation, including mid-chunk.
                # Pass all policy channels through once released, even if contact is lost.
                action = action.clone()
                action[release_step < 0, 7:] = 0.
            if args.grasp_state or args.intent_checkpoint:
                previous_contact_run = torch.where(alive & held, previous_contact_run + 1, 0)
            if args.trace_policy or args.contact_policy:
                last_height = (plate.root_pos_w[:,2]-origins[:,2]).clone()
                last_grip = action[:,6].clone()
            if trace_actions:
                approach_trace.record(applied=action)
            _, _, term, trunc, _ = env.step(action)
            # The cached spill event is the physics transition preceding any automatic reset.
            first_spill[alive & (first_spill<0) & (food.spill_event(env)>0)] = step
            success = env.termination_manager.get_term("served")
            mark("env_served", success)
            mark("strict_served", success & (times["dock_with_plate"] >= 0))
            for i, key in enumerate(("plate_dropped","plate_tipped"), 1):
                ends[alive & env.termination_manager.get_term(key)] = i
            ends[alive & trunc] = 3
            ends[alive & success] = 4
            length += alive.long()
            alive &= ~(term | trunc)
            step += 1
            if args.intent_checkpoint and step % 4 == 0:
                update_intent(action[:, 6])
            if step % 400 == 0:
                print("step",step,"alive",int(alive.sum()),"grasp",int((times["grasp"] >= 0).sum()),flush=True)
            if not alive.any():
                break
    if args.record_wrist_states:
        torch.save(wrist_samples,args.out/f"{args.name}_wrist.pt")
    if args.record_rl_approach:
        np.save(args.out / f"{args.name}_rim.npy", torch.stack(rl_distances).cpu().numpy())
    counts = {k: int((v >= 0).sum()) for k,v in times.items()}
    rows = []
    for i in range(n):
        row = dict(env_id=i, steps=int(length[i]), end=("unknown","drop","tip","timeout","served")[int(ends[i])],
                   milestones={k:int(v[i]) for k,v in times.items()}, peak_held_cm=float(peak_held[i]*100),
                   max_base_progress_m=float(peak_base[i]), pregrasp_base_progress_m=float(pregrasp_base[i]), min_rim_mm=float(closest[i]*1000))
        row.update(first_base_dock_step=int(first_base_dock[i]),
                   dock_xy=dock_xy[i].tolist(), table_xy=table_xy[i].tolist(),
                   food_xyz=initial_food_xyz[i,initial_food[i]].cpu().tolist(),
                   food_count=int(initial_food[i].sum()), first_spill_step=int(first_spill[i]),
                   first_direct_error_mm=float(first_direct_error[i]*1000) if first_close_step[i]>=0 else None,
                   first_wrist_deg=float(first_wrist_deg[i]) if first_close_step[i]>=0 else None,
                   first_close_step=int(first_close_step[i]), first_missed_step=int(first_missed_step[i]),
                   first_close_rim_mm=float(1000*first_close_error[i]) if first_close_step[i] >= 0 else None)
        if args.grip_probe is not None:
            row.update(probe_hold=bool(probe_hold[i]),probe_step=int(probe_at[i]),
                       probe_changed_open_steps=int(probe_changes[i]))
        if args.hold_base_until_lift:
            row.update(gate_release_step=int(release_step[i]), max_xy_while_waiting_m=float(gate_peak_xy[i]))
        if args.intent_checkpoint:
            row.update(used_retry_mode=bool(used_retry[i]), first_close_mode=int(close_mode[i]),
                       first_selected_mm=float(selected_mm[i]) if close_mode[i]>=0 else None,
                       first_selected_deg=float(selected_deg[i]) if close_mode[i]>=0 else None)
        if args.fixed_rim:
            row["plate_local_anchor_m"] = local_anchor[i].tolist()
            row["first_close_anchor_mm"] = float(1000*first_anchor_error[i]) if first_close_step[i]>=0 else None
        if directory:
            row["expert_max_position_error_m"] = float(prefix_error[i])
        if args.placement_probe:
            row.update(handoff_step=int(release_step[i]), placement_ready=bool(placement_ready[i]),
                       handoff_height_m=float(handoff_height[i]), handoff_xy_error_m=float(placement_xy[i]))
        if args.expert_prefix:
            row.update(handoff_step=int(release_step[i]), first_carry_loss_step=int(first_loss[i]),
                       loss_flags=dict(zip(("contact", "height", "tilt"), loss_components[i].tolist())),
                       uninterrupted_progress_m=float(uninterrupted_progress[i]))
            if release_step[i] >= 0:
                row.update(handoff_height_m=float(handoff_height[i]), handoff_tilt_deg=float(handoff_tilt[i]))
        rows.append(row)
    if video is not None:
        video.save(args.out, args.name, rows)
    if trace_actions:
        approach_trace.save(args.out / f"{args.name}_approach.npz")
    if args.grip_probe is not None:
        torch.save(probe_snapshots,args.out/f"{args.name}_probe.pt")
        np.save(args.out/f"{args.name}_commands.npy",torch.stack(probe_commands).cpu().numpy())
    if args.lift_trace:
        np.save(args.out/f"{args.name}_lift.npy",torch.stack(lift_history).cpu().numpy())
    final_metadata = {}
    if args.final_command_residual:
        max_change = float(final_max_change)
        if final_rng is None and not args.final_weights and max_change != 0:
            raise RuntimeError("Zero residual changed the base command")
        if final_trace:
            feat, latent, old_log = (torch.stack(values) for values in zip(*final_trace))
            behavior = dict(features=feat,latent=latent,old_log=old_log)
            if args.lift_stage_residual:
                behavior["active"] = torch.stack(active_history)
            torch.save(behavior,args.out/f"{args.name}_behavior.pt")
        final_metadata = dict(residual_site=site, residual_max_change=max_change,
                              residual_noise_seed=args.final_noise_seed,
                              residual_checkpoint=str(args.final_weights) if args.final_weights else None)
        if args.lift_stage_residual:
            assert float(outside_change)==0.
            final_metadata["max_change_outside_lift"] = float(outside_change)
            if final_rng is None:
                names = ("eligible_steps","upstream_open_steps","vetoed_open_steps","down_to_up_steps")
                final_metadata["lift_command_counts"] = dict(zip(names,lift_command_counts.tolist()))
    if args.grip_probe is not None:
        final_metadata.update(grip_probe_mirror=args.grip_probe,grip_probe_steps=10,grip_probe_height_m=.04)
    pipe.send(dict(**final_metadata,task=task, random_destination=args.random_destination, video_recorded=not args.no_video, layout=layout, episodes=n, episode_seconds=cfg.episode_length_s, step_dt=dt, counts=counts, scenes=rows,
                   first_grasp_diagnostic=args.first_grasp_diagnostic, trace_policy=args.trace_policy,
                   direct_before_close=args.direct_before_close,
                   carry_open_diagnostic=args.carry_open_diagnostic,
                   hold_base_until_lift=args.hold_base_until_lift, expert_drive=args.expert_drive,
                   expert_mode="placement-corrections" if args.collect_placement else "placement-handoff" if args.placement_probe else "contact-corrections" if args.collect_contact else "handoff" if args.expert_prefix else "replay" if args.expert_replay else None))
    env.close()


try:
    with Connection(args.fd) as connection:
        evaluate(connection)
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
os._exit(0)
