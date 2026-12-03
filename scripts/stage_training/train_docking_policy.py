"""Fit a terminal-approach chassis head to expert trajectories and perturbed terminal poses."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.controllers.docking_policy import DockingPolicy, docking_state


def dataset(index):
    samples = []
    clips = json.loads(index.read_text())
    for clip in clips:
        ep = torch.load(index.parent/clip["file"], weights_only=True, map_location="cpu", mmap=True)
        state = docking_state(ep["base_xyz"]-ep["base_xyz"][:1], ep["base_quat"], ep["base_measured_twist"], -1.15)
        phase = ep["phase"]
        selected = ((phase == 4) & (ep["route_fraction"] >= .5)) | ((phase >= 5) & (phase <= 7))
        span = slice(clip["start_frame"], clip["stop_frame_exclusive"])
        samples.append(tuple(v[span] for v in (state, ep["action"][:, 7:10], selected, phase)))
    return [torch.cat(items).cuda() for items in zip(*samples)], {c["seed"] for c in clips}


def perturb(x, command, pose_range, speed_range):
    # The collection expert uses a gain of 3 for scene-frame pose error.
    # A sampled pose change keeps its route time and feedforward velocity fixed.
    error = (torch.rand_like(x[:, :3])*2-1)*x.new_tensor(pose_range)
    speed = (torch.rand_like(x[:, 3:])*2-1)*x.new_tensor(speed_range)
    return x + torch.cat((error, speed), 1), (command + 3*error).clamp(-.5, .5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("runs/carry_arm_40/height_only.pt"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out/"supervised.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(4143)
    torch.set_num_threads(2)
    root = Path("runs/mobile_regrasp")
    (state, command, late, phase), seeds = dataset(root/"train_clips.json")
    (val, val_cmd, val_late, val_phase), held_out = dataset(root/"validation_clips.json")
    assert seeds.isdisjoint(held_out)
    model = DockingPolicy().cuda()
    # Fit the single-variable handoff boundary independently of the motor outputs.
    gate_opt = torch.optim.LBFGS(model.gate.parameters(), max_iter=80, line_search_fn="strong_wolfe")
    def gate_loss():
        gate_opt.zero_grad()
        pred = model.gate(state[:,1:2]).flatten()
        loss = F.binary_cross_entropy_with_logits(pred, late.float()) + 1e-6*model.gate.weight.square().sum()
        loss.backward()
        return loss
    gate_opt.step(gate_loss)
    drive = late & (phase == 4)
    parked = late & ~drive
    xd, ad = state[drive], command[drive]
    xp, ap = state[parked], command[parked]
    opt = torch.optim.AdamW(model.control.parameters(), lr=.001)
    for _ in range(2500):
        i = torch.randint(len(xd), (256,), device=state.device)
        j = torch.randint(len(xp), (256,), device=state.device)
        drive_x, drive_a = perturb(xd[i], ad[i], [.065,.07,.16], [.09,.12,.12])
        park_x, park_a = perturb(xp[j], ap[j], [.14,.22,.35], [.18,.30,.25])
        fine_x, fine_a = perturb(xp[j], ap[j], [.012,.012,.027], [.025,.025,.05])
        x = torch.cat((xd[i], xp[j], drive_x, park_x, fine_x))
        a = torch.cat((ad[i], ap[j], drive_a, park_a, fine_a))
        target = ((a-x[:,3:])/model.increment).clamp(-1,1)
        loss = F.smooth_l1_loss(model.normalized_delta(x), target, beta=.15)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        selected = model.selected(val)
        report = dict(seed=4143, steps=2500, train_seeds=sorted(seeds), valid_seeds=sorted(held_out),
                      drive_frames=int(drive.sum()), parked_frames=int(parked.sum()),
                      gate_boundary_error_y_m=float(-model.gate.bias/model.gate.weight.squeeze()),
                      gate_hits=int((selected & val_late).sum()), gate_false=int((selected & ~val_late).sum()),
                      gate_target=int(val_late.sum()), valid_frames=len(val))
        for label, subset in (("drive", val_late & (val_phase==4)), ("parked", val_late & (val_phase!=4))):
            error = model.commands(val[subset])-val_cmd[subset]
            report[label+"_mae"] = error.abs().mean(0).tolist()
            report[label+"_keep_speed_mae"] = (val[subset,3:]-val_cmd[subset]).abs().mean(0).tolist()
    ck = torch.load(args.base, mmap=True, weights_only=True, map_location="cpu")
    assert ck["carry_height_only"]
    ck["docking_policy"] = model.cpu().state_dict()
    ck["docking_training"] = dict(seed=4143, steps=2500, base=str(args.base))
    tmp = dest.with_suffix(".tmp")
    torch.save(ck,tmp)
    tmp.replace(dest)
    (args.out/"training.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
