"""Evaluate one frozen serving policy with the settings of experiment 53."""

import argparse
import json
from pathlib import Path
import subprocess

from artifacts import SERVING
from study import (
    DEFAULT_ROOT,
    BASE,
    METHODS,
    MODELS,
    ROOT,
    SEEDS,
    TEST,
    evaluation_command,
    visual,
    weights,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--method", choices=("base", *METHODS), default="base")
    parser.add_argument(
        "--seed", type=int, choices=SEEDS, default=42, help="Residual training seed"
    )
    parser.add_argument(
        "--scene", type=int, default=TEST[-1], help="Simulator scene seed"
    )
    parser.add_argument(
        "--gpu",
        type=int,
        choices=(2, 3),
        help="Default: odd scenes on 2, even scenes on 3",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")

    def require_file(path):
        if not path.is_file():
            parser.error(f"Missing experiment artifact: {path}")

    require_file(BASE)
    visual_checkpoint = visual(args.model)
    if visual_checkpoint:
        require_file(visual_checkpoint)
    checkpoint = None
    if args.method != "base":
        if ROOT == DEFAULT_ROOT:
            checkpoint = SERVING / args.model / f"seed{args.seed}" / f"{args.method}.pt"
        else:
            selection = ROOT / "selection.json"
            require_file(selection)
            rate = json.loads(selection.read_text())["chosen"]
            checkpoint = weights(args.model, args.seed, args.method, rate)
        require_file(checkpoint)
    gpu = args.gpu or (2 if args.scene % 2 else 3)
    cmd = evaluation_command(
        args.model, args.out, args.scene, checkpoint, gpu, args.num_envs, args.video
    )
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
