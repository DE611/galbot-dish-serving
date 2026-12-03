"""Predict the first gripper command on fixed held-out pre-close and close observations."""
import argparse
import json
import sys
from pathlib import Path
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.experiments.smolvla_recovery_ablation import load_supervised


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("recovery", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reopen-dir", type=Path, help="Evaluate correction onset for the reopen experiment.")
    args = p.parse_args()
    images, states = [], []
    files = sorted((args.recovery / "valid").glob("*.pt"))
    for path in files:
        episode = torch.load(path, mmap=True, map_location="cpu")
        close = episode["expert_close_step"]
        if args.reopen_dir:
            indices = [0]
            assert (episode["action"][:8, -1] > 0).all()
        else:
            indices = [close - 24, close]
            assert episode["action"][indices, -1].tolist() == [1., -1.]
        images.extend(episode["rgb"][indices].unbind())
        states.extend(episode["state"][indices].unbind())
    images, states = torch.stack(images), torch.stack(states)
    models = {"base": args.root / "supervised.pt", "low": args.out / "low/step50.pt",
              "paired": args.out / "paired/step50.pt"}
    if args.reopen_dir:
        del models["paired"]
        models["new"] = args.reopen_dir / "reopen/step50.pt"
    results = {}
    for name, path in models.items():
        actor, _, _ = load_supervised(args.root, path)
        actor.net.eval().requires_grad_(False)
        counts = torch.zeros(3, dtype=torch.int)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            batch = actor.inputs(images, states)
            for seed in range(84000, 84008):
                torch.manual_seed(seed)
                chunk = actor.net.predict_action_chunk(batch)
                if args.reopen_dir:
                    pred = chunk[:, :8, 6].float()
                    opened = (pred * actor.stats["action_std"][6] + actor.stats["action_mean"][6] >= 0).cpu()
                    counts[:2] += torch.stack([opened[:, 0].sum(), opened.all(dim=1).sum()]).int()
                    continue
                pred = chunk[:, 0, 6].float()
                command = pred * actor.stats["action_std"][6] + actor.stats["action_mean"][6]
                opened, closed = (command[::2] >= 0).cpu(), (command[1::2] < 0).cpu()
                counts += torch.stack([opened.sum(), closed.sum(), (opened & closed).sum()]).int()
        if args.reopen_dir:
            results[name] = dict(first_open=int(counts[0]), all_eight_open=int(counts[1]), predictions=len(files)*8)
        else:
            results[name] = dict(open=int(counts[0]), close=int(counts[1]), both=int(counts[2]), total=len(files)*8)
    target = args.reopen_dir / "onset.json" if args.reopen_dir else args.out / "heldout_grip.json"
    target.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
