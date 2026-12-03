"""Lift-stage RL on the food-loaded, translated-B task. Pin each scene to GPU 2 or 3."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from artifacts import BASE

ROOT = Path(os.environ.get("GALBOT_LIFT_RUN_DIR", "runs/lift_rl_51"))
SEED = int(os.environ.get("GALBOT_LIFT_SEED", "51"))
VISUAL = os.environ.get("GALBOT_LIFT_VISUAL")
ALGOS = ("ppo", "grpo")
G = 4
ROUNDS = 3
DIAGNOSTIC = tuple(range(1951101, 1951105))
TEST = tuple(range(1951401, 1951405))


def train_scenes(round_id):
    return (1951201 + round_id * 10, 1951202 + round_id * 10)


def folder(stage, label, scene):
    return ROOT / stage / label / str(scene)


def job(gpu, stage, label, scene, checkpoint=None, noise=None):
    dest = folder(stage, label, scene)
    dest.mkdir(parents=True, exist_ok=True)
    stem = f"policy43_scene{scene}"
    if (dest / (stem + ".json")).exists():
        return
    cmd = [
        "bash",
        "scripts/on_gpu.sh",
        str(gpu),
        sys.executable,
        "-u",
        "scripts/eval_mobile_serving.py",
        str(BASE),
        str(dest),
        "--require-study-checkpoint",
        "--scene-seeds",
        str(scene),
        "--num-envs",
        "16",
        "--episode-seconds",
        "24",
        "--food-stage",
        "F1",
        "--random-destination",
        "--no-video",
        "--lift-trace",
    ]
    if VISUAL:
        cmd += ["--visual-policy", VISUAL]
    if label != "base":
        cmd.append("--final-command-residual")
        if not label.startswith("previous_"):
            cmd.append("--lift-stage-residual")
    if checkpoint:
        cmd += ["--residual-checkpoint", str(checkpoint)]
    if noise is not None:
        cmd += ["--residual-noise-seed", str(noise)]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with (dest / "launcher.log").open("a") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("done", stage, label, scene, flush=True)


def execute(jobs):
    with (
        ThreadPoolExecutor(max_workers=2) as gpu2,
        ThreadPoolExecutor(max_workers=2) as gpu3,
    ):
        futures = []
        for stage, label, scene, weights, noise in jobs:
            gpu = 2 if scene % 2 else 3
            pool = gpu2 if gpu == 2 else gpu3
            futures.append(pool.submit(job, gpu, stage, label, scene, weights, noise))
        for future in futures:
            future.result()


def model(algo, round_id):
    return ROOT / "models" / f"{algo}_{round_id}.pt"


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "diagnose":
        execute([(stage, "base", s, None, None) for s in DIAGNOSTIC])
    elif stage == "collect":
        i = int(sys.argv[2])
        labels = ("shared",) if i == 1 else ALGOS
        execute(
            [
                (
                    f"learn{i}",
                    f"{a}_r{r}",
                    s,
                    None if i == 1 else model(a, i - 1),
                    SEED * 10000 + i * 100 + r,
                )
                for a in labels
                for r in range(G)
                for s in train_scenes(i)
            ]
        )
    elif stage == "test":
        weights = {
            "base": None,
            "ppo": model("ppo", ROUNDS),
            "grpo": model("grpo", ROUNDS),
            "previous_ppo": Path("runs/rl_final_50/models/ppo_shaped.pt"),
            "previous_grpo": Path("runs/rl_final_50/models/grpo_sparse.pt"),
        }
        execute([(stage, a, s, ck, None) for a, ck in weights.items() for s in TEST])
    else:
        raise ValueError(stage)
