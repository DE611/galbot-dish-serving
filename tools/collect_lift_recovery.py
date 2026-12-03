"""Collect expert corrections directly in the state visited by the visual policy."""
import torch
from isaaclab.utils.math import compute_pose_error, subtract_frame_transforms

from galbot_plate.lift_camera import lift_inputs
from galbot_plate.mdp import food


def collect(env, pipe, directory, seed, limit, layout, *, initial_ids=None, initial_quat=None, stages=None):
    frames = 267  # Same training windows as the original lift demonstrations.
    last_takeover = 300  # Leave time for the complete correction before the 600-step timeout.
    n, dev = env.num_envs, env.device
    robot, plate = env.scene["robot"], env.scene["plate"]
    ee = env.scene["ee_frame"].data
    q0 = ee.target_quat_w[:, 0].clone() if initial_quat is None else initial_quat
    scale = torch.as_tensor(env.cfg.actions.arm.scale, device=dev)
    idx = torch.arange(n, device=dev)
    begin = torch.full((n,), -1, device=dev, dtype=torch.long)
    close = begin.clone()
    grip_miss = torch.zeros_like(begin)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    ever_lifted = torch.zeros_like(alive)
    start = torch.zeros(n, 3, device=dev)
    locked = start.clone()
    trigger_dist = torch.zeros(n, device=dev)
    rim_offset = torch.tensor([0., food.RIM_R, food.RIM_Z], device=dev)
    up = torch.tensor([0., 0., 0.09], device=dev)
    rgb, state = lift_inputs(env)
    rgb_buf = torch.empty((n, frames, *rgb.shape[1:]), dtype=torch.uint8) if limit else None
    state_buf = torch.empty((n, frames, state.shape[-1]))
    action_buf = torch.empty((n, frames, 7))
    lift_buf = torch.zeros((n, frames), dtype=torch.bool)
    height_buf = torch.zeros(n, frames)
    finished = torch.zeros_like(alive)
    stable = torch.zeros_like(alive)
    if initial_ids is not None:
        alive &= initial_ids
        begin[alive] = 0
        start[alive] = ee.target_pos_w[alive, 0]
        trigger_dist[alive] = (ee.target_pos_w[:, 0] - food.rim_point(env)[0]).norm(dim=1)[alive]
    step = 0
    while step < last_takeover + frames:
        needs_policy = step < last_takeover and bool((alive & ~ever_lifted & (begin < 0)).any())
        if needs_policy:
            rgb, state = lift_inputs(env)
            pipe.send((rgb.cpu().numpy(), state.cpu().numpy(), alive.cpu().numpy()))
            chunk = torch.as_tensor(pipe.recv(), device=dev)
        else:
            if not (alive & (begin >= 0) & ~finished).any():
                break
            chunk = torch.zeros(n, 8, 7, device=dev)
        for policy_action in chunk.transpose(0, 1):
            tcp = ee.target_pos_w[:, 0]
            distance = (tcp - food.rim_point(env)[0]).norm(dim=1)
            # Intervene after at least five actually executed closing commands without
            # bilateral contact. The expert inherits the physical state without a reset.
            trigger = (alive & (begin < 0) & ~ever_lifted & (step < last_takeover) &
                       (grip_miss >= 5) & (distance > 0.008) & (distance < 0.12) &
                       ~food.finger_contact(env).all(-1))
            begin[trigger] = step
            start[trigger] = tcp[trigger]
            trigger_dist[trigger] = distance[trigger]
            age = step - begin
            record = alive & (begin >= 0) & (age < frames)
            rim = plate.data.root_pos_w + rim_offset
            # Open and clear the rim, align above it, then descend from a safe height.
            clear = start.clone()
            clear[:, 2] = torch.maximum(start[:, 2], rim[:, 2] + up[2])
            def ramp(t, duration):
                return (t / duration).clamp(0, 1).unsqueeze(-1)
            target = torch.lerp(start, clear, ramp(age + 1, 30))
            target = torch.lerp(target, rim + up, ramp(age - 30, 42))
            # Travel time varies with the distance at the failed close.
            descent_steps = (44 + 220 * trigger_dist).round()
            target = torch.lerp(target, rim, ramp(age - 72, descent_steps))
            aligned = ((tcp - rim).norm(dim=1) <= 0.0035)
            closing = record & (close < 0) & (age > 72) & aligned
            close[closing] = step
            locked[closing] = rim[closing]
            since_close = step - close
            lifted_target = locked + up * ramp(since_close - 32, 68)
            target = torch.where((close >= 0)[:, None], lifted_target, target)
            rp, rq = robot.data.root_pos_w, robot.data.root_quat_w
            des_p, des_q = subtract_frame_transforms(rp, rq, target, q0)
            ee_p, ee_q = subtract_frame_transforms(rp, rq, tcp, ee.target_quat_w[:, 0])
            delta = compute_pose_error(ee_p, ee_q, des_p, des_q)
            teacher = torch.cat([torch.cat(delta, -1) / scale, torch.where(close >= 0, -1., 1.)[:, None]], -1).clamp(-1, 1)
            action = torch.where(record[:, None], teacher, policy_action)
            ids, times = idx[record].cpu(), age[record].cpu()
            if len(ids) and rgb_buf is not None:
                rgb, state = lift_inputs(env)
                rgb_buf[ids, times] = rgb[record].cpu()
                state_buf[ids, times] = state[record].cpu()
                action_buf[ids, times] = action[record].cpu()
            _, _, term, trunc, _ = env.step(action)
            signals = food._bufs(env)
            ended = term | trunc
            if stages is not None:
                stages.update(step, action, record & ~ended, signals)
            if len(ids):
                lift_buf[ids, times] = (signals["lifted"] & ~ended)[record].cpu()
                height_buf[ids, times] = (plate.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2])[record].cpu()
            grip_miss = torch.where((policy_action[:, -1] < 0) & ~signals["grasped"] & (begin < 0),
                                    grip_miss + 1, 0)
            ever_lifted |= alive & signals["lifted"]
            alive &= ~ended
            just_finished = record & alive & (age == frames - 1)
            finished |= just_finished
            final_ids = idx[just_finished].cpu()
            stable[just_finished] = lift_buf[final_ids, -15:].all(dim=1).to(dev)
            step += 1
        if needs_policy:
            pipe.send(torch.zeros(n).numpy())
    selected = idx[stable].cpu().tolist()[:limit]
    for i in selected:
        ep = dict(rgb=rgb_buf[i].clone(), state=state_buf[i].clone(), action=action_buf[i].clone(),
                  lifted=lift_buf[i].clone(), height=height_buf[i].clone(), seed=seed, env_id=i,
                  dt=env.step_dt, takeover_step=int(begin[i]), expert_close_step=int(close[i]-begin[i]),
                  rim_distance_m=float(trigger_dist[i]))
        with (directory / f"seed{seed}_env{i}.pt").open("xb") as f:
            torch.save(ep, f)
    result = dict(seed=seed, layout=layout, attempted=n, intervened=int((begin >= 0).sum()),
                  completed=int(finished.sum()), stable=int(stable.sum()), saved=len(selected))
    if initial_ids is not None:
        held = lift_buf.unfold(1, 15, 1).all(dim=-1).any(dim=1)
        result["ever_stable_ids"] = idx.cpu()[held].tolist()
        result["eligible_ids"] = idx[initial_ids].cpu().tolist()
    if stages is not None:
        result["stage_by_env"] = stages.rows()
    pipe.send(result)
