"""Continue supervised lift training with or without recovery demonstrations."""
import argparse
import json
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.smolvla_lift import Demos, LiftPolicy, REV


def load_supervised(root, path):
    ckpt = torch.load(path, map_location="cpu")
    if ckpt["revision"] != REV:
        raise ValueError("Base model revision mismatch")
    actor = LiftPolicy(root, ckpt["stats"])
    params = {k: p for k, p in actor.net.named_parameters() if p.requires_grad}
    if params.keys() != ckpt["actor"].keys():
        raise ValueError("Incomplete supervised weights")
    actor.net.load_state_dict(ckpt["actor"], strict=False)
    return actor, ckpt["stats"], params


def train(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(84)
    original = Demos(args.root / "train")
    extra = Demos(args.recovery / "train") if args.condition != "original" else original
    valid = {k: Demos(path / "valid") for k, path in (("original", args.root), ("recovery", args.recovery))}
    actor, stats, params = load_supervised(args.root, args.root / "supervised.pt")
    opt = torch.optim.AdamW(params.values(), lr=5e-5)
    rng_a = torch.Generator().manual_seed(8401)
    rng_b = torch.Generator().manual_seed(8402)
    low_mix = args.condition in ("low", "paired", "reopen")
    steps = 50 if low_mix else 100
    n_extra = 1 if low_mix else 4
    paired_windows = []
    if args.condition == "paired":
        # After step 72 the expert closes as soon as it is within 3.5 mm.
        # A full pre-close window ends strictly before closing.
        for pair in range(steps // 2):
            if pair % len(extra.action) == 0:
                order = torch.randperm(len(extra.action), generator=rng_b)
            ep = order[pair % len(order)].reshape(1)
            close = torch.where(extra.action[int(ep.item()), :, -1] < 0)[0][0].reshape(1)
            before = close - torch.randint(16, 33, (1,), generator=rng_b)
            assert before.item() > 72
            starts = (before, close) if torch.rand((), generator=rng_b) < 0.5 else (close, before)
            paired_windows.extend((ep, start) for start in starts)
    for step in range(steps + 1):
        if step:
            actor.net.train()
            first = original.sample(8 - n_extra, rng_a)
            if paired_windows:
                second = extra.windows(*paired_windows[step - 1])
            elif args.condition == "reopen":
                # Match the random 7:1 baseline's episode draws; move only the
                # start time. The expert opens and retracts during steps 0..29.
                n, length = extra.action.shape[:2]
                ep = torch.randint(n, (1,), generator=rng_b)
                draw = torch.randint(length, (1,), generator=rng_b)
                start = torch.zeros_like(draw) if step % 2 else 1 + draw * 14 // length
                second = extra.windows(ep, start)
                assert (second[2][..., -1] > 0).all()
            else:
                second = extra.sample(n_extra, rng_b)
            opt.zero_grad(set_to_none=True)
            loss = actor.loss(*(torch.cat((a, b)) for a, b in zip(first, second)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            opt.step()
        if step in (0, 50, 100):
            actor.net.eval()
            report = {"step": step}
            for key, episodes in valid.items():
                with torch.no_grad(), torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(4321)
                    rng = torch.Generator().manual_seed(4321)
                    report[key] = sum(actor.loss(*episodes.sample(8, rng)).item() for _ in range(8)) / 8
            print(json.dumps(report), flush=True)
            if step:
                path = args.out / f"step{step}.pt"
                tmp = path.with_suffix(".tmp")
                torch.save(dict(actor={k: p.detach().cpu() for k, p in params.items()}, stats=stats,
                                step=step, parent_step=300, condition=args.condition, revision=REV), tmp)
                tmp.replace(path)


def evaluate(args):
    from scripts.experiments.smolvla_online import LastStepActorCritic, rollout
    args.out.mkdir(parents=True, exist_ok=True)
    actor, _, _ = load_supervised(args.root, args.checkpoint)
    actor.net.eval().requires_grad_(False)
    heads = LastStepActorCritic(actor.net.model.action_out_proj.in_features).cuda()
    seeds = (11131, 11132) if args.failure_banks else (10121, 10122)
    for seed in seeds:
        path = args.out / f"seed{seed}.json"
        if path.exists():
            raise FileExistsError(path)
        result, _ = rollout(actor, heads, seed, 64, path.with_suffix(".log"), False,
                            scene_metrics=True, inference_batch=32,
                            failure_bank=(args.failure_banks / f"seed{seed}.pt") if args.failure_banks else None,
                            save_bank=args.save_banks, expert_check=args.expert_check,
                            first_grasp_trace=path.with_suffix(".npz") if args.first_grasp_trace else None)
        result.update(seed=seed, checkpoint=str(args.checkpoint))
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k,v in result.items() if k != "scenes"}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    sub = parser.add_subparsers(dest="mode", required=True)
    training = sub.add_parser("train")
    training.add_argument("recovery", type=Path)
    training.add_argument("condition", choices=("mixed", "original", "low", "paired", "reopen"))
    evaluation = sub.add_parser("eval")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--failure-banks", type=Path)
    evaluation.add_argument("--first-grasp-trace", action="store_true")
    evaluation.add_argument("--save-banks", action="store_true")
    evaluation.add_argument("--expert-check", action="store_true")
    args = parser.parse_args()
    if args.mode == "eval" and (args.save_banks or args.expert_check) and not args.failure_banks:
        parser.error("Specify --failure-banks for capture or expert replay")
    torch.set_num_threads(4)
    if args.mode == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
