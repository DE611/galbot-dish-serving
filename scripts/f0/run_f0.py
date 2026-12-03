"""Run paired F0 reward experiments, one process at a time on each physical GPU."""
import argparse
import itertools
import json
import random
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True, help="New output directory")
parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
parser.add_argument("--rewards", nargs="+", choices=["legacy", "goal", "potential"], default=["legacy", "goal", "potential"])
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--iterations", type=int, default=300)
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--eval-envs", type=int, default=256)
parser.add_argument("--eval-seed", type=int, default=10001)


def run_worker(gpu, jobs, args):
    rows = []
    for seed, reward in jobs:
        path = args.out / f"{reward}_s{seed}"
        path.mkdir()
        common = ["--task", "Galbot-Plate-F0-v0", "--headless", "--reward", reward, "--gamma", str(args.gamma)]
        prefix = ["bash", "scripts/on_gpu.sh", str(gpu), sys.executable, "-u"]
        def run(script, options, log):
            with (path / log).open("w") as stream:
                subprocess.run(prefix + [script] + common + options, cwd=ROOT, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)

        print(f"GPU {gpu}: {reward}, seed {seed} ({path})", flush=True)
        training = path / "training"
        run("scripts/f0/train.py", ["--num_envs", str(args.num_envs), "--seed", str(seed),
                                 "--max_iterations", str(args.iterations), "--log_dir", str(training)], "train.log")
        checkpoint = training / f"model_{args.iterations - 1}.pt"
        result = path / "eval.json"
        run("scripts/f0/play_compare.py", ["--trained", str(checkpoint), "--seed", str(args.eval_seed),
                                        "--eval", str(args.eval_envs), "--output", str(result)], "eval.log")
        rows.append(dict(json.loads(result.read_text()), train_seed=seed, gpu=gpu,
                         env_steps=args.iterations * args.num_envs * 24))
    return rows


def summarize(rows):
    summary = {}
    for reward in sorted({row["reward"] for row in rows}):
        group = [row for row in rows if row["reward"] == reward]
        by_metric = {}
        for metric in ("grasped", "lifted", "lifted_near", "settled", "success"):
            rates = [row[metric] for row in group]
            interval = None
            if len(rates) > 1:
                rng = random.Random(0)
                means = sorted(statistics.mean(rng.choices(rates, k=len(rates))) for _ in range(10000))
                interval = [means[249], means[9749]]
            by_metric[metric] = {"mean": statistics.mean(rates), "seed_bootstrap_95ci": interval}
        summary[reward] = by_metric
    return {"summary": summary, "runs": rows}


if __name__ == "__main__":
    args = parser.parse_args()
    if min(args.iterations, args.num_envs, args.eval_envs) < 1 or not 0 < args.gamma <= 1:
        parser.error("Counts must be positive and gamma must be in (0, 1].")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.rewards)) != len(args.rewards):
        parser.error("Supply distinct seeds and reward variants.")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = list(itertools.product(args.seeds, args.rewards))
    with ThreadPoolExecutor(2) as pool:
        workers = [pool.submit(run_worker, gpu, jobs[i::2], args) for i, gpu in enumerate((2, 3))]
        rows = [row for worker in workers for row in worker.result()]
    result = summarize(rows)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
