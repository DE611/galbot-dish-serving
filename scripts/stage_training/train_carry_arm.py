"""Supervise the carry branch on expert actions and local fixed-target pose corrections."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.controllers.carry_arm import CarryArm, features
from scripts.stage_training.prepare_grasp_intent import make_trace
from scripts.controllers.rim_anchor import rotate
from scripts.stage_training.train_contact_policy import demo_contact_features


def dataset(index, device="cuda"):
    clips = json.loads(index.read_text())
    samples = []
    for clip in clips:
        path = index.parent/clip["file"]
        ep = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
        poses = make_trace(path, Path("runs/mobile_anchor_300/replay"))
        g, x = features(demo_contact_features(ep), poses["wrist"], poses["plate_q"],
                        ep["base_measured_twist"], ep["goal_local_xyz"]-ep["plate_xyz"])
        span = slice(clip["start_frame"], clip["stop_frame_exclusive"])
        samples.append(tuple(v[span] for v in (g, x, ep["phase"], ep["action"][:, 2:6])))
    return [torch.cat(t).to(device) for t in zip(*samples)], {c["seed"] for c in clips}


def quaternion(v):
    angle = v.norm(dim=-1, keepdim=True)
    return torch.cat(((angle/2).cos(), v * (.5*torch.sinc(angle/(2*torch.pi)))), -1)


def augment(x, a, dz, rotation):
    # At a fixed target pose, a positive hand displacement subtracts from the expert
    # position error. For rotations the new error is R_error * inverse(R_perturb).
    q = quaternion(rotation)
    moved = x.clone()
    moved[:, :2] += dz
    moved[:, 2:5] = rotate(q, x[:, 2:5])
    moved[:, 5:8] = rotate(q, x[:, 5:8])
    original = quaternion(a[:, 1:4]*.05)
    w, v = original[:, :1], original[:, 1:]
    qw, qv = q[:, :1], -q[:, 1:]
    target_w = w*qw - (v*qv).sum(-1, keepdim=True)
    target_v = w*qv + qw*v + torch.cross(v, qv, dim=-1)
    length = target_v.norm(dim=-1, keepdim=True)
    rotvec = 2*torch.atan2(length, target_w)*target_v/length.clamp_min(1e-9)
    return moved, torch.cat((a[:, :1]-dz/.01, rotvec[:, :2]/.05), -1).clamp(-1, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=Path("runs/gripper_39/supervised.pt"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out/"supervised.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(4043)
    torch.set_num_threads(2)
    root = Path("runs/mobile_regrasp")
    (g, x, phase, a), train_seeds = dataset(root/"train_clips.json")
    (vg, vx, vp, va), valid_seeds = dataset(root/"validation_clips.json")
    assert train_seeds.isdisjoint(valid_seeds)
    carry = phase == 4
    cx, ca = x[carry], a[carry]
    # Do not infer an unclipped expert target from saturated commands.
    usable = ca.abs().amax(1) < .95
    ux, ua = cx[usable], ca[usable]
    model = CarryArm().cuda()
    model.gate_mean.copy_(g.mean(0))
    model.gate_scale.copy_(g.std(0).clamp_min(.003))
    model.arm_mean.copy_(cx.mean(0))
    model.arm_scale.copy_(cx.std(0).clamp_min(.02))
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    w = torch.bincount(phase).float().rsqrt()
    for step in range(1, 1801):
        ids = torch.randint(len(g), (512,), device=g.device)
        gate_loss = F.binary_cross_entropy_with_logits(model.gate(g[ids]), carry[ids].float(), reduction="none")
        weight = w[phase[ids]]
        ids = torch.randint(len(cx), (256,), device=g.device)
        aug = torch.randint(len(ux), (256,), device=g.device)
        dz = (torch.rand(256, 1, device=g.device)*2-1)*.018
        rot = (torch.rand(256, 3, device=g.device)*2-1)*.10
        rot[:, 2] = 0.
        shifted, expected = augment(ux[aug], ua[aug], dz, rot)
        target = torch.cat((ca[ids, :3], expected))
        predicted = model.commands(torch.cat((cx[ids], shifted)))
        loss = (gate_loss*weight).sum()/weight.sum() + 3*F.smooth_l1_loss(predicted, target, beta=.08)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        selected = model.gate(vg) >= 0
        mask = vp == 4
        ref = va[mask, :3]
        mae = (model.commands(vx[mask])-ref).abs().mean(0)
        stats = dict(train_frames=len(g), train_carry=len(cx), perturbation_pool=len(ux),
                     validation_frames=len(vg), validation_carry=int(mask.sum()),
                     gate_hits=int((selected & mask).sum()), gate_false=int((selected & ~mask).sum()),
                     control_mae=mae.tolist(), constant_mae=(ref-ca[:, :3].mean(0)).abs().mean(0).tolist())
    ck = torch.load(args.base, weights_only=True, map_location="cpu", mmap=True)
    assert "gripper_head" in ck
    ck["carry_arm"] = model.cpu().state_dict()
    ck["carry_training"] = dict(seed=4043, steps=1800, base=str(args.base))
    tmp = dest.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(dest)
    (args.out/"training.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(stats)


if __name__ == "__main__":
    main()
