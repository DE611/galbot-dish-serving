"""Equal-budget actor-LR pilot, three-seed residual training and locked physical evaluation."""

import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from artifacts import BASE, same_artifact, visual

DEFAULT_ROOT = Path("runs/baseline_rl_53")
ROOT = Path(os.environ.get("GALBOT_STUDY_DIR", DEFAULT_ROOT))
CODE = Path(__file__).resolve().parent
CORE = Path("runs/lift_rl_51")
MODELS = ("smolvla", "act", "diffusion")
METHODS = ("ppo", "grpo")
SEEDS = (42, 51, 52)
RATES = (0.001, 0.002, 0.004)
VALID = (1953501, 1953502)
TEST = (1953601, 1953602, 1953603, 1953604)
PILOT = 53


def rate_tag(lr):
    return f"lr{round(lr * 1e6)}"


def train_root(name, seed, lr):
    if seed == PILOT:
        return ROOT / "pilot" / name
    if ROOT == DEFAULT_ROOT and name == "smolvla" and lr == 0.002:
        if seed == 51:
            return CORE
        if seed == 52:
            return Path("runs/lift_followup_52/seed52")
        return ROOT / "smolvla" / "seed42"
    return ROOT / "train" / rate_tag(lr) / name / f"seed{seed}"


def train_env(name, seed, folder):
    env = dict(os.environ, GALBOT_LIFT_RUN_DIR=str(folder), GALBOT_LIFT_SEED=str(seed))
    env.pop("GALBOT_LIFT_VISUAL", None)
    if visual(name):
        env["GALBOT_LIFT_VISUAL"] = str(visual(name))
    return env


def train(name, seed, lr):
    root = train_root(name, seed, lr)
    root.mkdir(parents=True, exist_ok=True)
    if name == "smolvla" and seed in SEEDS and lr != 0.002:
        # First-round behavior is identical at every learning rate (the actor is still zero).
        original = train_root(name, seed, 0.002) / "learn1"
        if original.is_dir() and not (root / "learn1").exists():
            (root / "learn1").symlink_to(original.resolve(), target_is_directory=True)
    env = train_env(name, seed, root)
    for i in range(1, 2 if seed == PILOT else 4):

        def path(a):
            return (
                root
                / "models"
                / (f"{a}_{rate_tag(lr)}.pt" if seed == PILOT else f"{a}_{i}.pt")
            )

        if all(
            path(a).exists() and path(a).with_suffix(".json").exists() for a in METHODS
        ):
            continue
        print("training", name, seed, lr, i, flush=True)
        with (root / "runtime.log").open("a") as log:
            subprocess.run(
                [sys.executable, "-u", str(CODE / "run.py"), "collect", str(i)],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
            args = [sys.executable, "-u", str(CODE / "fit.py"), str(i), str(lr)]
            if seed == PILOT:
                args += ["--pilot"]
            subprocess.run(
                args, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )


def weights(name, seed, method, lr):
    root = train_root(name, seed, lr)
    return (
        root
        / "models"
        / (f"{method}_{rate_tag(lr)}.pt" if seed == PILOT else f"{method}_3.pt")
    )


def directory(split, name, tag, scene):
    return ROOT / split / name / tag / str(scene)


def evaluation_command(name, folder, scene, checkpoint, gpu, num_envs=16, video=False):
    cmd = [
        "bash",
        "scripts/on_gpu.sh",
        str(gpu),
        sys.executable,
        "-u",
        "scripts/eval_mobile_serving.py",
        str(BASE),
        str(folder),
        "--require-study-checkpoint",
        "--scene-seeds",
        str(scene),
        "--num-envs",
        str(num_envs),
        "--episode-seconds",
        "24",
        "--food-stage",
        "F1",
        "--random-destination",
    ]
    if not video:
        cmd.append("--no-video")
    if visual(name):
        cmd.extend(["--visual-policy", str(visual(name))])
    if checkpoint:
        cmd.extend(
            [
                "--final-command-residual",
                "--lift-stage-residual",
                "--residual-checkpoint",
                str(checkpoint),
            ]
        )
    return cmd


def evaluate(split, name, tag, scene, ck):
    folder = directory(split, name, tag, scene)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / f"policy43_scene{scene}.json").exists():
        return
    gpu = 2 if scene % 2 else 3
    cmd = evaluation_command(name, folder, scene, ck, gpu)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with (folder / "launcher.log").open("a") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("complete", split, name, tag, scene, flush=True)


def schedule(jobs):
    with (
        ThreadPoolExecutor(max_workers=2) as gp2,
        ThreadPoolExecutor(max_workers=2) as gp3,
    ):
        futures = [(gp2 if j[3] % 2 else gp3).submit(evaluate, *j) for j in jobs]
        for f in futures:
            f.result()


def read_run(split, name, tag, scene, ck):
    d = directory(split, name, tag, scene)
    result = json.loads((d / f"policy43_scene{scene}.json").read_text())
    assert same_artifact(result["checkpoint"], BASE)
    assert same_artifact(result.get("visual_checkpoint"), visual(name))
    assert same_artifact(result.get("residual_checkpoint"), ck)
    assert (
        result.get("residual_noise_seed") is None
        and result.get("grip_probe_mirror") is None
    )
    assert result.get("residual_site") == ("grasp-to-lift" if ck else None)
    assert (
        result["expert_mode"] is None
        and result["train_seed"] == 43
        and result["episodes"] == 16
    )
    assert (
        result["scene_seed"] == scene
        and result["episode_seconds"] == 24
        and result["task"] == "Galbot-Plate-Mobile-F1-RandomB-v0"
    )
    assert all(
        result[k]
        for k in (
            "intent",
            "learned_approach",
            "learned_contact",
            "learned_gripper",
            "learned_carry_arm",
            "learned_docking",
            "learned_placement",
            "learned_wrist",
        )
    )
    layout = [
        result["layout"],
        [
            (r["env_id"], r["food_xyz"], r["table_xy"], r["dock_xy"])
            for r in result["scenes"]
        ],
    ]
    device = (d / "launcher.log").read_text().splitlines()[0]
    assert "UUID" in device
    return result, (layout, device)


def select():
    cells = {}
    for name in MODELS:
        for method in METHODS:
            rates = {}
            for lr in RATES:
                tag = method + "_" + rate_tag(lr)
                counts = []
                for s in VALID:
                    result, layout = read_run(
                        "validation", name, tag, s, weights(name, PILOT, method, lr)
                    )
                    _, ref = read_run(
                        "validation",
                        "smolvla",
                        "ppo_" + rate_tag(RATES[0]),
                        s,
                        weights("smolvla", PILOT, "ppo", RATES[0]),
                    )
                    assert layout == ref
                    counts.append(result["counts"]["strict_served"])
                rates[rate_tag(lr)] = sum(counts)
            cells[name + "_" + method] = rates
    scores = {lr: sum(v[rate_tag(lr)] for v in cells.values()) for lr in RATES}
    chosen = max((0.002, 0.001, 0.004), key=scores.get)
    record = dict(
        pilot_seed=PILOT,
        validation_scenes=VALID,
        cells=cells,
        totals=scores,
        chosen=chosen,
    )
    (ROOT / "selection.json").write_text(json.dumps(record, indent=2) + "\n")
    print("selection", record, flush=True)
    return chosen


def main():
    for name in MODELS:
        for lr in RATES:
            train(name, PILOT, lr)
    schedule(
        [
            ("validation", n, m + "_" + rate_tag(lr), s, weights(n, PILOT, m, lr))
            for n in MODELS
            for m in METHODS
            for lr in RATES
            for s in VALID
        ]
    )
    lr = select()
    for n in MODELS:
        for seed in SEEDS:
            train(n, seed, lr)
    jobs = []
    for n in MODELS:
        jobs.extend(("test", n, "base", s, None) for s in TEST)
        jobs.extend(
            ("test", n, f"{m}{seed}", s, weights(n, seed, m, lr))
            for seed in SEEDS
            for m in METHODS
            for s in TEST
        )
    schedule(jobs)


if __name__ == "__main__":
    main()
