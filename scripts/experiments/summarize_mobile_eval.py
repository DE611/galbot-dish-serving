"""Check the paired mobile rollout design, decode recorded videos, and aggregate scene outcomes."""
import argparse
import collections
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from scipy.stats import beta


def interval(k, n):
    return [0. if k == 0 else float(beta.ppf(.025, k, n-k+1)),
            1. if k == n else float(beta.ppf(.975, k+1, n-k))]


def summarize(root):
    protocol = json.loads((root/"protocol.json").read_text())
    baseline = {}
    summary = {}
    movies = []
    for policy in protocol["policy_seeds"]:
        rows = []
        for seed in protocol["scene_seeds"]:
            b = json.loads((root / f"policy{policy}_scene{seed}.json").read_text())
            assert (b["train_seed"], b["scene_seed"], b["execute"]) == (policy, seed, protocol["executed_per_observation"])
            assert b["episodes"] == len(b["scenes"]) == protocol["environments_per_scene_seed"]
            state = np.asarray(b["layout"])
            np.testing.assert_allclose(state, baseline.setdefault(seed, state), atol=1e-5, rtol=0)
            for r in b["scenes"]:
                assert r["end"] != "unknown"
                assert ("video" in r) == (r["milestones"]["env_served"] >= 0)
                for field in ("video", "diagnostic_video"):
                    if field in r:
                        with imageio.get_reader(root / r[field]) as reader:
                            total = reader.count_frames()
                            reader.get_data(total-1)
                            assert total == (r["steps"]+3)//4
                        movies.append(dict(train_seed=policy, scene_seed=seed, env_id=r["env_id"],
                                           file=r[field], outcome=r["end"], steps=r["milestones"],
                                           peak_held_cm=r["peak_held_cm"]))
            rows.extend(b["scenes"])
        stages = {}
        for stage in rows[0]["milestones"]:
            k = sum(r["milestones"][stage] >= 0 for r in rows)
            stages[stage] = dict(count=k, fraction=k/len(rows), ci95=interval(k,len(rows)))
        summary[policy] = dict(episodes=len(rows), stages=stages, endings=dict(collections.Counter(r["end"] for r in rows)),
                               max_held_cm=max(r["peak_held_cm"] for r in rows),
                               base_halfway_any_plate_state=sum(r["max_base_progress_m"]>=.575 for r in rows))
    result = dict(by_training_seed=summary, verified_videos=movies,
                  ci_method="Per-policy two-sided exact binomial intervals over scenes; policies share scenes.")
    (root/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    for seed,v in summary.items():
        print(seed, {k:x["count"] for k,x in v["stages"].items()}, v["endings"], v["max_held_cm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    summarize(parser.parse_args().root)
