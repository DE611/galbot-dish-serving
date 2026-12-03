"""Compare mobile policies or controllers evaluated on matched scenes."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(baseline, candidate):
    protocol = json.loads((candidate / "protocol.json").read_text())
    seeds = protocol["policy_seeds"]
    rows = [[], []]
    for seed in seeds:
        groups = [[], []]
        for scene in protocol["scene_seeds"]:
            name = f"policy{seed}_scene{scene}.json"
            old, new = [json.loads((p / name).read_text()) for p in (baseline, candidate)]
            np.testing.assert_allclose(old["layout"], new["layout"], rtol=0, atol=1e-5)
            assert old["episodes"] == new["episodes"] == protocol["environments_per_scene_seed"]
            for group, trial in zip(groups, (old, new)):
                assert trial["train_seed"] == seed and trial["scene_seed"] == scene
                assert [s["env_id"] for s in trial["scenes"]] == list(range(trial["episodes"]))
                group.extend(trial["scenes"])
        for dataset, group in zip(rows, groups):
            dataset.append(group)

    def array(dataset, fn):
        return np.array([[fn(r) for r in group] for group in dataset])

    old, new = rows
    n = len(old[0])
    resamples = np.random.default_rng(24024).integers(n, size=(10000, n))
    results = {}
    def rate_result(old_lo, old_hi, new_hits):
        # All three policies use the same 48 scenes. Keep their results together
        # when sampling scene indices. Bracket both missing original observations.
        dl = new_hits.astype(float) - old_hi
        dh = new_hits.astype(float) - old_lo
        return dict(original_min=old_lo.sum(1).tolist(), original_max=old_hi.sum(1).tolist(),
                    paired=new_hits.sum(1).tolist(),
                    delta_pp=[100*dl.mean(), 100*dh.mean()],
                    ci95_pp=[100*np.quantile(dl[:, resamples].mean(axis=(0, 2)), .025),
                             100*np.quantile(dh[:, resamples].mean(axis=(0, 2)), .975)])
    for k in old[0][0]["milestones"]:
        a, b = [array(ds, lambda r: r["milestones"][k] >= 0) for ds in (old, new)]
        results[k] = dict(**rate_result(a, a, b), gained=int((~a & b).sum()), lost=int((a & ~b).sum()))

    # Older recordings without a pre-grasp measure still give an exact value
    # for a failed grasp and an upper bound for a successful one.
    lo = array(old, lambda r: r.get("pregrasp_base_progress_m", r["max_base_progress_m"] if r["milestones"]["grasp"] < 0 else 0.))
    hi = array(old, lambda r: r.get("pregrasp_base_progress_m", r["max_base_progress_m"]))
    actual = array(new, lambda r: r["pregrasp_base_progress_m"])
    results["pregrasp_over8cm"] = rate_result(lo > .08, hi > .08, actual > .08)
    new_medians = np.median(actual[:, resamples], axis=(0, 2))
    results["median_pregrasp_excursion_m"] = dict(
        original_bounds=[float(np.median(lo)), float(np.median(hi))], paired=float(np.median(actual)),
        delta_ci95_m=[float(np.quantile(new_medians - np.median(hi[:, resamples], axis=(0, 2)), .025)),
                      float(np.quantile(new_medians - np.median(lo[:, resamples], axis=(0, 2)), .975))],
        by_seed_original_bounds=np.stack((np.median(lo,axis=1),np.median(hi,axis=1)),axis=1).tolist(),
        by_seed_paired=np.median(actual,axis=1).tolist())
    out = dict(train_seeds=seeds, matched_scenes_per_model=n, metrics=results,
               note="95% percentile intervals resample the paired scene IDs, conditional on the three fitted seeds. "
                    "When pre-grasp progress was not recorded for a successful grasp it is bounded by zero and the full-trial maximum.")
    (candidate / "paired_comparison.json").write_text(json.dumps(out,indent=2)+"\n")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.baseline,args.candidate),indent=2))
