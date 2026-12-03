"""Continue a mobile SmolVLA checkpoint on its three native chassis outputs."""
import argparse
import json
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.smolvla_lift import CHUNK, EXECUTE, REV, LiftPolicy, MobileServingDemos


class DriveWindows(MobileServingDemos):
    def __init__(self, index, poses):
        super().__init__(index, hand_rim_poses=poses, fixed_rim=True)
        self.starts = []
        for clip, demo in zip(json.loads(index.read_text()), self.episodes, strict=True):
            ep = torch.load(index.parent / clip["file"], map_location="cpu", weights_only=True, mmap=True)
            frames = slice(clip["start_frame"], clip["stop_frame_exclusive"])
            phase = ep["phase"][frames]
            progress = ep["route_fraction"][frames]
            drive = phase == 4
            # The expert's phase and route fraction only choose training windows.
            groups = [drive & (progress < .75), drive & (progress >= .75), (phase >= 5) & (phase <= 7)]
            starts = [group[:len(phase)-CHUNK+1].nonzero().flatten() for group in groups]
            if not all(len(v) for v in starts) or len(phase) != len(demo["state"]):
                raise ValueError(f"Incomplete drive or docking demonstration: {clip['file']}")
            self.starts.append(starts)

    def batch(self, rng, size, group=None):
        samples = []
        for i in torch.randint(len(self.episodes), (size,), generator=rng).tolist():
            stage = int(torch.randint(3, (), generator=rng)) if group is None else group
            candidates = self.starts[i][stage]
            t = candidates[int(torch.randint(len(candidates), (), generator=rng))].item()
            ep = self.episodes[i]
            samples.append((ep["rgb"][t], ep["state"][t], ep["action"][t:t+CHUNK]))
        return tuple(torch.stack(items) for items in zip(*samples))


@torch.inference_mode()
def validate(actor, data):
    errors = {}
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(31415)
        rng = torch.Generator().manual_seed(31415)
        for group, name in enumerate(("drive", "deceleration", "parked")):
            squared = []
            for _ in range(4):
                rgb, state, target = data.batch(rng, 8, group)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prediction = actor.net.predict_action_chunk(actor.inputs(rgb, state))
                action = prediction[:, :EXECUTE].float() * actor.stats["action_std"] + actor.stats["action_mean"]
                squared.append((action.clamp(-1, 1).cpu()[:, :, 7:10] - target[:, :EXECUTE, 7:10]).square())
            errors[name] = torch.cat(squared).mean((0, 1)).sqrt().tolist()
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("runs/mobile_regrasp"))
    parser.add_argument("--poses", type=Path, default=Path("runs/mobile_anchor_300/replay"))
    parser.add_argument("--hub", type=Path, default=Path("runs/f0_smolvla/hub"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "supervised.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(4)
    torch.manual_seed(44)
    rng = torch.Generator().manual_seed(44)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    assert ck["revision"] == REV and ck["fixed_rim"] and ck["hand_rim"] and ck["step"] == 300
    train = DriveWindows(args.data / "train_clips.json", args.poses)
    valid = DriveWindows(args.data / "validation_clips.json", args.poses)
    assert train.seeds.isdisjoint(valid.seeds) and train.instruction == valid.instruction == ck["instruction"]
    actor = LiftPolicy(args.out, ck["stats"], instruction=ck["instruction"], hub=args.hub)
    params = dict(actor.net.named_parameters())
    assert set(ck["actor"]) == {k for k, v in params.items() if v.requires_grad}
    actor.net.load_state_dict(ck["actor"], strict=False)
    actor.net.eval().requires_grad_(False)
    head = actor.net.model.action_out_proj
    head.requires_grad_(True)
    # With no weight decay, clearing the other rows' gradients pins them exactly.
    optimizer = torch.optim.Adam(head.parameters(), lr=3e-4)
    before = validate(actor, valid)
    steps, size = 300, 8
    pad = torch.zeros(size, CHUNK, dtype=torch.bool)
    for step in range(1, steps+1):
        optimizer.zero_grad(set_to_none=True)
        loss = actor.loss(*train.batch(rng, size), pad)
        loss.backward()
        for param in head.parameters():
            param.grad[:7].zero_()
            param.grad[10:].zero_()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 50 == 0:
            print(step, float(loss.detach()), flush=True)
    after = validate(actor, valid)
    changes = {}
    for name, initial in ck["actor"].items():
        updated = params[name].detach().cpu()
        if name in ("model.action_out_proj.weight", "model.action_out_proj.bias"):
            assert torch.equal(initial[:7], updated[:7]) and torch.equal(initial[10:], updated[10:])
            delta = (updated[7:10] - initial[7:10]).abs().reshape(3, -1)
            changes[name] = delta.amax(1).tolist()
            assert min(changes[name]) > 0
            ck["actor"][name] = updated
        else:
            assert torch.equal(initial, updated), name
    assert len(changes) == 2
    ck.pop("valid_loss", None)  # The parent checkpoint's metric predates this fine-tuning.
    ck.update(step=ck["step"]+steps, drive_steps=steps, parent_checkpoint=str(args.checkpoint))
    tmp = path.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)
    report = dict(train_clips=len(train.episodes), valid_clips=len(valid.episodes),
                  train_scene_seeds=sorted(train.seeds), valid_scene_seeds=sorted(valid.seeds),
                  steps=steps, batch=size, lr=3e-4, max_parameter_changes=changes,
                  validation_rmse_before=before, validation_rmse_after=after)
    (args.out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
