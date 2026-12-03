"""Audit original demonstration tensors and query the frozen policy on held-out expert observations."""
import argparse
from collections import Counter
import json
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.experiments.smolvla_recovery_ablation import load_supervised


def audit(directory):
    samples = []
    closing_steps = Counter()
    by_seed = Counter()
    ids, frames = set(), []
    stuck = 0
    for p in sorted(directory.glob("*.pt")):
        e = torch.load(p, mmap=True, map_location="cpu")
        image, state, action = e["rgb"], e["state"], e["action"]
        assert image.dtype == torch.uint8 and image.shape == (267, 192, 192, 3)
        assert state.shape == (267, 9) and action.shape == (267, 7) and abs(e["dt"] - .02) < 1e-7
        assert state.isfinite().all() and action.isfinite().all() and action.abs().max() <= 1
        assert set(action[:, -1].tolist()) == {-1., 1.}
        flips = torch.where(action[1:, -1] != action[:-1, -1])[0] + 1
        assert len(flips) == 1 and action[flips[0], -1] < 0
        closing_steps[int(flips.item())] += 1
        by_seed[int(e["seed"])] += 1
        key = (int(e["seed"]), int(e["env_id"]))
        assert key not in ids
        ids.add(key)
        pixels = image[:, ::4, ::4]
        stuck += (pixels[1:] == pixels[:-1]).flatten(1).all(1).sum().item()
        frames.append((pixels.flatten(1).amax(1) == pixels.flatten(1).amin(1)).sum().item())
        if directory.name == "valid":
            samples.append(e)
    return dict(episodes=len(ids), by_seed=by_seed, close_step=closing_steps, flat_frames=sum(frames),
                repeated_adjacent_frames=stuck, frames=len(ids)*267), samples, ids


def query(actor, samples):
    times = [0, 32, 60, 96, 128, 144, 154, 155, 160, 180]
    counts = []
    for t in times:
        images = torch.stack([e["rgb"][t] for e in samples])
        state = torch.stack([e["state"][t] for e in samples])
        targets = torch.stack([e["action"][t:t+8] for e in samples]).cuda()
        row = dict(step=t, expert_first_close=int((targets[:, 0, -1] < 0).sum()), scenes=len(samples))
        for name, rgb in (("matched", images), ("swapped", images.roll(1, 0))):
            batch = actor.inputs(rgb, state)
            closed = 0
            errors = []
            for seed in range(84000, 84008):
                torch.manual_seed(seed)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = actor.net.predict_action_chunk(batch)[:, :8].float()
                pred = (pred * actor.stats["action_std"] + actor.stats["action_mean"]).clamp(-1, 1)
                closed += int((pred[:, 0, -1] < 0).sum())
                errors.append((pred[:, :, :3] - targets[:, :, :3]).norm(dim=-1).mean().item() * 10)
            row[name] = dict(first_close=closed, predictions=len(samples)*8, translation_mae_norm_mm=sum(errors)/len(errors))
        counts.append(row)
    return counts


def finger_test(actor, episodes):
    # Paired counterfactual: hold the image and all seven arm joints at the
    # observation time, replace only the two measured finger positions.
    rows = []
    for frame in (155, 160):
        images = torch.stack([e["rgb"][frame] for e in episodes])
        for fingers in (155, 160):
            state = torch.stack([e["state"][frame] for e in episodes]).clone()
            state[:, -2:] = torch.stack([e["state"][fingers, -2:] for e in episodes])
            batch = actor.inputs(images, state)
            closed = []
            for seed in range(84000, 84008):
                torch.manual_seed(seed)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    output = actor.net.predict_action_chunk(batch)[:, 0, 6].float()
                closed.append((output * actor.stats["action_std"][6] + actor.stats["action_mean"][6] < 0).tolist())
            rows.append(dict(frame=frame, fingers=fingers, closed=sum(map(sum, closed)),
                             predictions=8*len(episodes), closed_by_draw=closed))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, _, train_ids = audit(args.root / "train")
    valid, samples, valid_ids = audit(args.root / "valid")
    assert train_ids.isdisjoint(valid_ids)
    actor, _, _ = load_supervised(args.root, args.root / "supervised.pt")
    actor.net.eval().requires_grad_(False)
    result = dict(train=train, valid=valid, heldout=query(actor, samples), finger_test=finger_test(actor, samples))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
