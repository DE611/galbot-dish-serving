"""Aggregate the default and matched recovery evaluations for experiments 13–15."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def mid(values):
    vals = [v for v in values if v is not None]
    return round(median(vals), 3) if vals else None


def compare(reference, other, keys):
    a = {k for k in keys if reference[k]["stable"]}
    b = {k for k in keys if other[k]["stable"]}
    return dict(gained=len(b-a), lost=len(a-b), both=len(a&b), neither=len(keys-(a|b)))


def summarize(out, previous):
    models = ("base", "mixed50", "mixed100", "low", "paired")
    totals = {}
    long_rows = []
    for task, seeds in (("default", (10121,10122)), ("recovery", (11131,11132))):
        scenes, layout = {}, {}
        for model in models:
            directory = out / f"{model}_{task}"
            if task == "default" and model in ("mixed50", "mixed100"):
                directory = previous / f"{model}_eval"
            rows = {}
            for seed in seeds:
                data = json.loads((directory / f"seed{seed}.json").read_text())
                assert data["layout"] == layout.setdefault(seed, data["layout"]) and data["seed"] == seed
                assert data["step_dt"] == .02 and len(data["scenes"]) == 64
                assert sorted(r["env_id"] for r in data["scenes"]) == list(range(64))
                assert data["stable_lift"] == sum(r["stable"] for r in data["scenes"])
                if task == "recovery":
                    assert data["episodes"] == sum(r["eligible"] for r in data["scenes"])
                for row in data["scenes"]:
                    assert row["stable"] == (row["max_lift_steps"] >= 15)
                    if row.get("eligible", True):
                        rows[(seed,row["env_id"])] = row
            scenes[model] = rows
        common = set.intersection(*(set(v) for v in scenes.values()))
        if not common:
            raise ValueError(f"No matched {task} states")
        result = dict(common=len(common), models={}, pairs={}, layouts=layout)
        for model in models:
            rows = [scenes[model][k] for k in sorted(common)]
            linked = [r for r in rows if r.get("contact_close_step") is not None]
            result["models"][model] = dict(eligible=len(scenes[model]), stable=sum(r["stable"] for r in rows),
                per_seed=[sum(scenes[model][k]["stable"] for k in common if k[0] == s) for s in seeds],
                grasped=sum(r["max_contact_steps"] > 0 for r in rows),
                lifted=sum(r["max_lift_steps"] > 0 for r in rows),
                first_close_mm=mid(r["rim_at_close_mm"] for r in rows),
                contact_linked=len(linked) if "contact_close_step" in rows[0] else None,
                contact_linked_mm=mid(r["contact_close_mm"] for r in linked),
                contact_s=mid(r["max_contact_steps"]*.02 for r in rows if r["max_contact_steps"]))
            for (seed,i),row in sorted(scenes[model].items()):
                long_rows.append(dict(task=task,model=model,seed=seed,in_common=(seed,i) in common,**row))
        for a,b in (("base","mixed50"),("base","mixed100"),("base","low"),("base","paired"),
                    ("mixed50","low"),("low","paired")):
            result["pairs"][a+"__"+b] = compare(scenes[a], scenes[b], common)
        result["common_per_seed"] = [sum(k[0]==s for k in common) for s in seeds]
        if task == "recovery":
            ik_success = set()
            for seed in seeds:
                expert = json.loads((out/"ik_check"/f"seed{seed}.json").read_text())
                assert expert["layout"] == layout[seed]
                eligible = {(seed, i) for i in expert["eligible_ids"]}
                assert {k for k in common if k[0] == seed} <= eligible
                ik_success.update((seed, i) for i in expert["ever_stable_ids"])
            result["expert_stable"] = len(common & ik_success)
        totals[task] = result
    totals["heldout_gripper"] = json.loads((out/"heldout_grip.json").read_text())
    (out/"summary.json").write_text(json.dumps(totals,indent=2)+"\n")
    with (out/"paired_scenes.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(r.keys() for r in long_rows))))
        writer.writeheader()
        writer.writerows(long_rows)
    return totals


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("previous",type=Path)
    args=parser.parse_args()
    print(json.dumps(summarize(args.out,args.previous),indent=2))
