"""Aggregate fixed-step policies on a common held-out scene panel."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import beta, t


def binomial_interval(k, n):
    low = beta.ppf(.025, k, n-k+1) if k else 0.
    high = beta.ppf(.975, k+1, n-k) if k < n else 1.
    return [100*low, 100*high]


def training_interval(rates):
    n, center = len(rates), mean(rates)
    if min(rates) == max(rates):
        # With independent seed rates Y in [0,1], P(all Y=0) <= (1-E[Y])**n.
        bound = .025 ** (1/n)
        if center == 0:
            return "boundary", [0., 100*(1-bound)]
        if center == 1:
            return "boundary", [100*bound, 100.]
        return "constant_sample", None
    margin = t.ppf(.975, n-1) * stdev(rates) / math.sqrt(n)
    return "t", [100*max(0., center-margin), 100*min(1., center+margin)]


def summarize(root):
    cfg = json.loads((root / "protocol.json").read_text())
    seeds, evals = cfg["training_seeds"], cfg["evaluation_seeds"]
    stages = [*cfg["secondary_metrics"], cfg["primary_metric"]]
    layouts, trials, matrices = {}, {}, {}
    n = cfg["scenes_per_evaluation_seed"]
    totals = n * len(evals)
    for seed in seeds:
        directory = root / f"seed{seed}"
        counts = {stage: 0 for stage in stages}
        matrices[seed] = {}
        for e in evals:
            row = json.loads((directory / f"serving_{e}.json").read_text())
            if (row["train_seed"], row["eval_seed"], row["checkpoint_step"], row["episodes"]) != (
                seed, e, cfg["checkpoint_update"], n
            ):
                raise ValueError(f"Wrong trial in {directory}, eval {e}")
            if layouts.setdefault(e, row["layout"]) != row["layout"]:
                raise ValueError(f"Different scene layout for eval seed {e}")
            for stage in stages:
                events = row["stage_steps"][stage]
                reached = sum(s >= 0 for s in events)
                if len(events) != n or reached != row["stage_counts"][stage]:
                    raise ValueError(f"Malformed stage {stage} in {directory}, eval {e}")
                counts[stage] += reached
            matrices[seed][e] = row["stage_counts"]
        trials[seed] = {stage: dict(successes=k, total=totals, percent=100*k/totals,
                                    fixed_policy_binomial_ci95=binomial_interval(k, totals))
                        for stage, k in counts.items()}
    if len(set(layouts.values())) != len(evals):
        raise ValueError("Duplicate evaluation layouts")
    report = {}
    for stage in stages:
        rates = [trials[seed][stage]["successes"] / totals for seed in seeds]
        method, interval = training_interval(rates)
        report[stage] = dict(mean_percent=100*mean(rates), training_ci95=interval, method=method)
    return dict(protocol=cfg, layout_hashes=layouts, per_training_seed=trials,
                stage_counts_by_training_and_eval_seed=matrices, aggregate=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = summarize(args.root)
    (args.root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2))
