"""Fit only the gripper head on complete expert histories with indexed supervision."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.controllers.contact_policy import HORIZON, ContactPolicy
from scripts.controllers.gripper_policy import GripperPolicy, gripper_features
from scripts.stage_training.train_contact_policy import demo_contact_features


def load_clips(index):
    clips = json.loads(index.read_text())
    samples = []
    for clip in clips:
        ep = torch.load(index.parent/clip["file"], mmap=True, weights_only=True, map_location="cpu")
        contact = demo_contact_features(ep)
        x = gripper_features(contact, ep["goal_local_xyz"] - ep["plate_xyz"])
        steps = torch.arange(0, len(x), HORIZON)
        future = steps[:, None] + torch.arange(HORIZON)
        pos = future.clamp_max(len(x)-1)
        valid = (future >= clip["start_frame"]) & (future < clip["stop_frame_exclusive"])
        phase = ep["phase"][pos].masked_fill(~valid, -1)
        opened = ep["action"][pos, 6] >= 0
        samples.append((x[steps], phase, opened, contact[steps]))
    batch = [pad_sequence(seq, batch_first=True, padding_value=pad).cuda()
             for seq, pad in zip(zip(*samples), (0., -1, False, 0.))]
    return batch, clips


@torch.no_grad()
def evaluate(model, previous, data):
    x, phase, opened, contact = data
    logits, _ = model(x)
    specialize, predicted_open = (logits >= 0).unbind(-1)
    modes = previous(contact)[0].argmax(-1)
    selected = specialize & (modes == 0)
    rows = {}
    for stage in range(11):
        mask = phase == stage
        used = selected & mask
        rows[stage] = dict(frames=int(mask.sum()), teacher_open=int(opened[mask].sum()),
                           correct_binary=int((predicted_open[mask] == opened[mask]).sum()),
                           selected=int(used.sum()), selected_open=int(predicted_open[used].sum()))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=Path("runs/contact_transition_37/expert_fit/supervised.pt"))
    parser.add_argument("--data", type=Path, default=Path("runs/mobile_regrasp"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out/"supervised.pt"
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(3943)
    torch.set_num_threads(2)
    train, clips = load_clips(args.data/"train_clips.json")
    valid, held_out = load_clips(args.data/"validation_clips.json")
    assert {c["seed"] for c in clips}.isdisjoint(c["seed"] for c in held_out)
    x, phase, opened, _ = train
    counts = torch.bincount(phase[phase >= 0])
    assert len(counts) == 11 and (counts > 0).all()
    weights = counts.float().rsqrt()
    model = GripperPolicy().cuda()
    pool = x[(phase >= 0).any(-1)]
    model.mean.copy_(pool.mean(0))
    model.scale.copy_(pool.std(0).clamp_min(.003))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    for step in range(1, 1001):
        ids = torch.randint(len(x), (16,), device=x.device)
        stages = phase[ids]
        target = torch.stack((stages >= 4, opened[ids]), -1).float()
        logits, _ = model(x[ids])
        errors = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(-1)
        weight = weights[stages.clamp_min(0)] * (stages >= 0)
        loss = (errors * weight).sum() / weight.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        if step % 200 == 0:
            print(step, float(loss), flush=True)
    ck = torch.load(args.base, mmap=True, weights_only=True, map_location="cpu")
    previous = ContactPolicy().cuda().eval()
    previous.load_state_dict(ck["contact_head"])
    metrics = evaluate(model.eval(), previous, valid)
    ck["gripper_head"] = model.cpu().state_dict()
    ck["gripper_training"] = dict(seed=3943, steps=1000, base=str(args.base))
    tmp = output.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(output)
    info = dict(train_clips=len(clips), valid_clips=len(held_out), train_steps=counts.tolist(),
                recipe=ck["gripper_training"], validation=metrics)
    (args.out/"training.json").write_text(json.dumps(info, indent=2)+"\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
