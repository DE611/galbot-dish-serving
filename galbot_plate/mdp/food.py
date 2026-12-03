"""Plate + food MDP terms. All per-step task state is computed once in `_state()` and cached."""

from __future__ import annotations

import math

import torch

from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_from_euler_xyz,
    subtract_frame_transforms,
)

# keep in sync with tools/make_plate_usd.py
PLATE_TOP = 0.008  # base disk top above plate origin (plate origin = bottom center)
RIM_R = 0.108  # rim wall center radius: fingers pinch the rim wall here
RIM_Z = 0.032  # TCP height above plate origin at pinch; fingertips are 2.0 cm past the TCP (tools/scripted_check.py)
ON_PLATE_R = 0.12  # food counts as "on plate" inside this radius ...
ON_PLATE_Z = (-0.005, 0.06)  # ... and inside this height band (plate frame)
FOOD_R_MAX = 0.045  # food center spawn radius; + max half-size 2 cm < 7.1 cm where the open inner finger lands
FOOD_MIN_GAP = 0.032  # min center distance between spawned foods
TABLE_Z = 0.0  # table top (world z, env-local)
LIFT_H = 0.04
SETTLE_SECONDS = 0.30


# ---------------------------------------------------------------- buffers / cached state


def _bufs(env):
    if not hasattr(env, "_pf"):
        k = env.scene["foods"].num_objects
        env._pf = dict(
            active=torch.zeros(env.num_envs, k, dtype=torch.bool, device=env.device),
            on_prev=torch.zeros(env.num_envs, k, dtype=torch.bool, device=env.device),
            was_lifted=torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            in_transit=torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            carried_near=torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            ever_spilled=torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            settled_steps=torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
            step=-1,
        )
    return env._pf


def food_on_plate(env) -> torch.Tensor:
    """(N, K) bool: active food inside the plate disk/height band, in plate frame."""
    plate, foods = env.scene["plate"], env.scene["foods"]
    p, q = plate.data.root_pos_w, plate.data.root_quat_w
    k = foods.num_objects
    rel = quat_apply_inverse(q.repeat_interleave(k, 0), (foods.data.object_link_pos_w - p[:, None]).reshape(-1, 3))
    rel = rel.view(-1, k, 3)
    r = rel[..., :2].norm(dim=-1)
    on = (r < ON_PLATE_R) & (rel[..., 2] > ON_PLATE_Z[0]) & (rel[..., 2] < ON_PLATE_Z[1])
    return on & _bufs(env)["active"]


def on_fraction(on: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """Fraction of active foods still on the plate; 1.0 when an env has no food."""
    n = active.sum(-1)
    return torch.where(n > 0, on.sum(-1) / n.clamp(min=1), torch.ones_like(n, dtype=torch.float))


def plate_normal_z(env) -> torch.Tensor:
    return matrix_from_quat(env.scene["plate"].data.root_quat_w)[:, 2, 2]


def finger_contact(env, thresh: float = 0.5) -> torch.Tensor:
    """(N, 2) bool: each finger touches the plate (filtered contact force)."""
    f = [env.scene[n].data.force_matrix_w[:, 0, 0].norm(dim=-1) for n in ("finger_l", "finger_r")]
    return torch.stack(f, -1) > thresh


def rim_point(env):
    """Rim pinch point closest (in yaw) to the TCP, world frame; plus the radial unit vector."""
    plate = env.scene["plate"]
    p, q = plate.data.root_pos_w, plate.data.root_quat_w
    tcp = env.scene["ee_frame"].data.target_pos_w[:, 0]
    d = quat_apply_inverse(q, tcp - p)
    d[:, 2] = 0.0
    d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    pt = d * RIM_R
    pt[:, 2] = RIM_Z
    return p + quat_apply(q, pt), quat_apply(q, d)


def goal_pos_w(env, command_name: str = "plate_goal") -> torch.Tensor:
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)[:, :3]
    return robot.data.root_pos_w + quat_apply(robot.data.root_quat_w, cmd)


def _state(env):
    """Everything the rewards need, computed once per env step (before resets)."""
    b = _bufs(env)
    if b["step"] == env.common_step_counter:
        return b
    plate = env.scene["plate"]
    z = plate.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2] - TABLE_Z
    contact = finger_contact(env)
    grasped = contact.all(-1)
    lifted = grasped & (z > LIFT_H)
    b["was_lifted"] |= lifted
    on = food_on_plate(env)
    goal = goal_pos_w(env)
    d_goal = (goal - plate.data.root_pos_w).norm(dim=-1)
    d_goal_xy = (goal - plate.data.root_pos_w)[:, :2].norm(dim=-1)
    nz = plate_normal_z(env)
    placed = b["was_lifted"] & (d_goal_xy < 0.03) & (z < 0.01) & (nz > 0.97) & ~contact.any(-1)
    spilled = (b["on_prev"] & ~on).sum(-1)
    # A lift only at the destination after dragging the plate is not a carry.
    # The lower height threshold tolerates contact/height jitter in flight.
    b["in_transit"] &= z > 0.02
    b["in_transit"] |= lifted & (d_goal_xy > 0.12)
    lifted_near = b["in_transit"] & lifted & (d_goal_xy < 0.05)
    b["carried_near"] |= lifted_near
    b["ever_spilled"] |= spilled > 0
    stable = placed & b["carried_near"] & (z >= -0.005) & (plate.data.root_lin_vel_w.norm(dim=-1) < 0.03)
    stable &= plate.data.root_ang_vel_w.norm(dim=-1) < 0.15
    b["settled_steps"] = torch.where(stable, b["settled_steps"] + 1, 0)
    settled = b["settled_steps"] >= math.ceil(SETTLE_SECONDS / env.step_dt)
    b.update(
        step=env.common_step_counter,
        grasped=grasped,
        lifted=lifted,
        carry=grasped & b["was_lifted"],
        on=on,
        on_frac=on_fraction(on, b["active"]),
        spilled=spilled.float(),
        lifted_near=lifted_near,
        settled=settled,
        served=settled & ~b["ever_spilled"],
        d_goal=d_goal,
        nz=nz,
        placed=placed,
    )
    b["on_prev"] = on
    return b


# ---------------------------------------------------------------- observations (no cache: also run after resets)


def _to_base(env, pos_w):
    r = env.scene["robot"].data
    return subtract_frame_transforms(r.root_pos_w, r.root_quat_w, pos_w)[0]


def tcp_pose_b(env):
    r = env.scene["robot"].data
    ee = env.scene["ee_frame"].data
    p, q = subtract_frame_transforms(r.root_pos_w, r.root_quat_w, ee.target_pos_w[:, 0], ee.target_quat_w[:, 0])
    return torch.cat([p, q], -1)


def plate_state_b(env):
    """plate pos(3), normal(3), lin vel(3), ang vel(3) in robot base frame."""
    plate, rq = env.scene["plate"].data, env.scene["robot"].data.root_quat_w
    n = matrix_from_quat(plate.root_quat_w)[:, :, 2]
    return torch.cat(
        [
            _to_base(env, plate.root_pos_w),
            quat_apply_inverse(rq, n),
            quat_apply_inverse(rq, plate.root_lin_vel_w),
            quat_apply_inverse(rq, plate.root_ang_vel_w),
        ],
        -1,
    )


def rim_minus_tcp_b(env):
    pt, _ = rim_point(env)
    return quat_apply_inverse(env.scene["robot"].data.root_quat_w, pt - env.scene["ee_frame"].data.target_pos_w[:, 0])


def goal_minus_plate_b(env):
    return quat_apply_inverse(
        env.scene["robot"].data.root_quat_w, goal_pos_w(env) - env.scene["plate"].data.root_pos_w
    )


def food_rel_plate(env):
    """(N, K*3) food positions in plate frame, zeroed for inactive slots."""
    plate, foods = env.scene["plate"].data, env.scene["foods"]
    k = foods.num_objects
    rel = quat_apply_inverse(
        plate.root_quat_w.repeat_interleave(k, 0), (foods.data.object_link_pos_w - plate.root_pos_w[:, None]).reshape(-1, 3)
    ).view(-1, k, 3)
    return (rel * _bufs(env)["active"][..., None]).reshape(env.num_envs, -1)


def food_active(env):
    return _bufs(env)["active"].float()


def food_rel_vel(env):
    """(N, K*3) food velocity relative to the plate (critic only)."""
    v = env.scene["foods"].data.object_link_vel_w[..., :3] - env.scene["plate"].data.root_lin_vel_w[:, None]
    return (v * _bufs(env)["active"][..., None]).reshape(env.num_envs, -1)


def finger_contact_obs(env):
    return finger_contact(env).float()


def serving_progress(env):
    b = _bufs(env)
    dwell = (b["settled_steps"] * env.step_dt / SETTLE_SECONDS).clamp(max=1)
    return torch.stack((b["was_lifted"], b["in_transit"], b["carried_near"], b["ever_spilled"], dwell), dim=-1)


# ---------------------------------------------------------------- rewards


def reach_rim(env, std: float):
    pt, _ = rim_point(env)
    return 1.0 - torch.tanh((pt - env.scene["ee_frame"].data.target_pos_w[:, 0]).norm(dim=-1) / std)


def tcp_align(env):
    """Fingers point down (TCP x = approach) and open along the plate radius (TCP y)."""
    _, radial = rim_point(env)
    rot = matrix_from_quat(env.scene["ee_frame"].data.target_quat_w[:, 0])
    down = (-rot[:, 2, 0]).clamp(min=0.0)
    side = (rot[:, :, 1] * radial).sum(-1).abs()
    return down * side


def grasped(env):
    return _state(env)["grasped"].float()


def lifted(env):
    return _state(env)["lifted"].float()


def transport(env, std: float):
    s = _state(env)
    return s["carry"].float() * s["on_frac"] * (1.0 - torch.tanh(s["d_goal"] / std))


def food_kept(env):
    s = _state(env)
    has_food = _bufs(env)["active"].any(-1)
    return (s["grasped"] & has_food).float() * s["on_frac"]


def spill_event(env):
    return _state(env)["spilled"]


def food_slip(env):
    s = _state(env)
    v = env.scene["foods"].data.object_link_vel_w[..., :3] - env.scene["plate"].data.root_lin_vel_w[:, None]
    return s["grasped"].float() * ((v.square().sum(-1)) * s["on"]).sum(-1)


def plate_tilt(env):
    s = _state(env)
    return s["grasped"].float() * (1.0 - s["nz"])


def plate_acc(env):
    s = _state(env)
    acc = env.scene["plate"].data.body_acc_w[:, 0]
    return s["grasped"].float() * (acc[:, :3].square().sum(-1) + 0.1 * acc[:, 3:].square().sum(-1))


def placed(env):
    s = _state(env)
    return s["placed"].float() * s["on_frac"]


def served(env):
    return _state(env)["served"]


def serving_potential(env):
    """Bounded geometric progress at the current physical state, including after reset."""
    p = env.scene["plate"].data.root_pos_w
    height = ((p[:, 2] - env.scene.env_origins[:, 2] - TABLE_Z) / LIFT_H).clamp(0, 1)
    distance = (goal_pos_w(env) - p)[:, :2].norm(dim=-1)
    approach = 0.5 * (reach_rim(env, 0.10) + reach_rim(env, 0.015))
    holding = finger_contact(env).all(-1)
    return torch.where(holding, 1 + height * (2 - torch.tanh(distance / 0.15)), approach)


def potential_difference(env, gamma):
    current = serving_potential(env).masked_fill(env.termination_manager.terminated, 0)
    return (gamma * current - _bufs(env)["previous_potential"]) / env.step_dt


# ---------------------------------------------------------------- terminations


def plate_dropped(env, min_z: float = -0.05):
    return env.scene["plate"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2] < min_z


def plate_tipped(env, max_angle: float = math.radians(45)):
    return plate_normal_z(env) < math.cos(max_angle)


# ---------------------------------------------------------------- events


def reset_plate_and_food(env, env_ids, x_range, y_range, n_range, park=(0.9, 0.9, -0.77),
                         pinch_starts=None, pinch_probability=0.0, ordered_pinch_starts=False):
    """Random plate pose on the table, then n~U[n_range] foods placed on it without overlap; the rest parked."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    plate, foods = env.scene["plate"], env.scene["foods"]
    n, k, dev = len(env_ids), foods.num_objects, env.device
    origins = env.scene.env_origins[env_ids]

    # plate
    pos = torch.stack(
        [
            torch.empty(n, device=dev).uniform_(*x_range),
            torch.empty(n, device=dev).uniform_(*y_range),
            torch.full((n,), TABLE_Z + 0.001, device=dev),
        ],
        -1,
    ) + origins
    yaw = torch.empty(n, device=dev).uniform_(-math.pi, math.pi)
    quat = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    plate.write_root_pose_to_sim(torch.cat([pos, quat], -1), env_ids)
    plate.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids)

    # foods: rejection sampling, one slot at a time
    n_act = torch.randint(n_range[0], n_range[1] + 1, (n,), device=dev)
    active = torch.arange(k, device=dev)[None] < n_act[:, None]
    xy = torch.zeros(n, k, 2, device=dev)
    for i in range(k):
        cand = torch.rand(n, 32, 2, device=dev)
        r = FOOD_R_MAX * cand[..., 0].sqrt()
        a = 2 * math.pi * cand[..., 1]
        c = torch.stack([r * torch.cos(a), r * torch.sin(a)], -1)  # (n, 32, 2)
        ok = torch.ones(n, 32, dtype=torch.bool, device=dev)
        for j in range(i):
            ok &= (c - xy[:, j : j + 1]).norm(dim=-1) > FOOD_MIN_GAP
        pick = torch.where(ok.any(-1), ok.float().argmax(-1), torch.zeros(n, dtype=torch.long, device=dev))
        xy[:, i] = c[torch.arange(n, device=dev), pick]
        # ponytail: no valid candidate -> slot dropped (rare at K<=5, r=5cm)
        active[:, i] &= ok.any(-1)
    local = torch.cat([xy, torch.full((n, k, 1), PLATE_TOP + 0.016, device=dev)], -1)
    food_pos = pos[:, None] + quat_apply(quat.repeat_interleave(k, 0), local.view(-1, 3)).view(n, k, 3)
    park_pos = origins[:, None] + torch.tensor(park, device=dev) + torch.stack(
        [torch.arange(k, device=dev) * 0.08, torch.zeros(k, device=dev), torch.zeros(k, device=dev)], -1
    )
    food_pos = torch.where(active[..., None], food_pos, park_pos)
    food_quat = torch.zeros(n, k, 4, device=dev)
    food_quat[..., 0] = 1.0
    foods.write_object_link_pose_to_sim(torch.cat([food_pos, food_quat], -1), env_ids=env_ids)
    foods.write_object_link_velocity_to_sim(torch.zeros(n, k, 6, device=dev), env_ids=env_ids)

    b = _bufs(env)
    b["active"][env_ids] = active
    b["on_prev"][env_ids] = active
    b["was_lifted"][env_ids] = False
    b["in_transit"][env_ids] = False
    b["carried_near"][env_ids] = False
    b["ever_spilled"][env_ids] = False
    b["settled_steps"][env_ids] = 0
    if pinch_starts:
        robot = env.scene["robot"]
        if "pinch_bank" not in b:
            bank = torch.load(pinch_starts, weights_only=True, map_location=dev)
            if bank["joint_names"] != list(robot.joint_names) or not len(bank["plate_pose"]):
                raise ValueError("Pinch-start bank is empty or has a different robot joint layout")
            b["pinch_bank"] = bank
        bank = b["pinch_bank"]
        if ordered_pinch_starts and (len(bank["plate_pose"]) != env.num_envs or pinch_probability != 1):
            raise ValueError("Ordered evaluation needs one pinch start per environment and probability 1")
        selected = env_ids if ordered_pinch_starts else env_ids[torch.rand(n, device=dev) < pinch_probability]
        if selected.numel():
            samples = selected if ordered_pinch_starts else torch.randint(len(bank["plate_pose"]), (len(selected),), device=dev)
            q = bank["joint_pos"][samples]
            pose = bank["plate_pose"][samples]
            pose[:, :3] += env.scene.env_origins[selected]
            robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=selected)
            robot.set_joint_position_target(q, env_ids=selected)
            plate.write_root_pose_to_sim(pose, selected)


def gripper_shaping(env, pinch_dist: float = 0.008, near_dist: float = 0.05):
    """Before the first lift: command OPEN while approaching the rim, CLOSE once at the pinch point.
    History: no shaping -> hovered 2 cm outside the rim with the gripper closed; 'open near rim' only ->
    parked exactly on the pinch point with the gripper open and never closed."""
    pt, _ = rim_point(env)
    d = (pt - env.scene["ee_frame"].data.target_pos_w[:, 0]).norm(dim=-1)
    close_cmd = env.action_manager.action[:, -1] < 0  # BinaryJointPositionAction: negative = close
    good = torch.where(d < pinch_dist, close_cmd, ~close_cmd) & (d < near_dist)
    return (good & ~_bufs(env)["was_lifted"]).float()
