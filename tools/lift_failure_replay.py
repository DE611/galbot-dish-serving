"""Record/replay a common policy prefix before a paired recovery evaluation."""
import torch
from galbot_plate.lift_camera import lift_inputs
from galbot_plate.mdp import food


def failure_prefix(env, pipe, path, save, layout, seed):
    # Fixed switch time for every policy. Exclude initial scenes that do not
    # satisfy the failure predicate at this exact time.
    n = env.num_envs
    ref = None if save else torch.load(path, map_location="cpu")
    if ref and (ref["layout"] != layout or ref["seed"] != seed):
        raise ValueError("Failure bank does not match the initialized scene")
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    lifted = torch.zeros_like(alive)
    miss = torch.zeros(n, dtype=torch.long, device=env.device)
    actions = []
    for chunk_idx in range(30):  # step 240, at 4.8 seconds
        rgb, state = lift_inputs(env)
        if save:
            pipe.send((rgb.cpu().numpy(), state.cpu().numpy(), alive.cpu().numpy()))
            chunk = torch.as_tensor(pipe.recv(), device=env.device)
            actions.append(chunk.cpu())
        else:
            chunk = ref["actions"][chunk_idx].to(env.device)
        assert chunk.shape == (n, 8, 7)
        for cmd in chunk.transpose(0, 1):
            _, _, term, trunc, _ = env.step(cmd.clamp(-1, 1))
            sig = food._bufs(env)
            miss = torch.where((cmd[:, -1] < 0) & ~sig["grasped"], miss + 1, 0)
            lifted |= alive & sig["lifted"]
            alive &= ~(term | trunc)
        if save:
            pipe.send(torch.zeros(n).numpy())
    ee = env.scene["ee_frame"].data.target_pos_w[:, 0]
    dist = (ee - food.rim_point(env)[0]).norm(dim=1)
    contact = food.finger_contact(env)
    selected = alive & ~lifted & (miss >= 5) & (dist > .008) & (dist < .12) & ~contact.all(-1)
    r, p = env.scene["robot"].data, env.scene["plate"].data
    position = torch.cat((r.joint_pos, p.root_pose_w, ee), -1).cpu()
    velocity = torch.cat((r.joint_vel, p.root_vel_w), -1).cpu()
    if save:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            torch.save(dict(seed=seed, layout=layout, selected=selected.cpu(), actions=torch.stack(actions),
                            position=position, velocity=velocity, contact=contact.cpu(), distance=dist.cpu()), f)
        matched = torch.ones(n, dtype=torch.bool)
    else:
        pos_err = (ref["position"] - position).abs().amax(dim=1)
        vel_err = (ref["velocity"] - velocity).abs().amax(dim=1)
        matched = ((pos_err <= 1e-4) & (vel_err <= 1e-3) & (ref["contact"] == contact.cpu()).all(1)
                   & (ref["selected"] == selected.cpu()))
        print(f"[replay] reference {int(ref['selected'].sum())}, matched eligible "
              f"{int((ref['selected'] & matched).sum())}", flush=True)
        selected &= ref["selected"].to(env.device) & matched.to(env.device)
    pipe.send("start_recovery")
    return selected, dist, (chunk[:, -1, -1] < 0), matched
