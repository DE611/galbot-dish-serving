"""Check matched scenes and aggregate timing and lift outcomes for experiment 16."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def recovery_rows(directory, previous, model):
    rows = []
    for seed in (11131, 11132):
        filename = f"seed{seed}.json"
        bank = read(previous / "base_recovery" / filename)
        expected = {r["env_id"] for r in bank["scenes"] if r["eligible"]}
        folder = "expert" if model == "expert" else f"{model}_recovery"
        run = read(directory / folder / filename)
        assert run["layout"] == bank["layout"]
        if model == "expert":
            assert set(run["eligible_ids"]) == expected
            stable = set(run["ever_stable_ids"])
            times = {i: run["stage_by_env"][i] for i in expected}
        else:
            selected = [r for r in run["scenes"] if r["eligible"]]
            assert {r["env_id"] for r in selected} == expected
            assert all(r["replay_matched"] for r in selected)
            stable = {r["env_id"] for r in selected if r["stable"]}
            times = {r["env_id"]: r["recovery_stages"] for r in selected}
        for i, t in sorted(times.items()):
            for stage, prerequisite in (("physical_open", "open_cmd"), ("retract", "physical_open"),
                                        ("rim_after_open", "physical_open"), ("rim_after_retract", "retract"),
                                        ("contact_after_rim", "rim_after_open"), ("stable_after_contact", "contact_after_rim")):
                assert t[stage] is None or t[prerequisite] is not None and t[stage] >= t[prerequisite]
            assert t["stable_after_contact"] is None or i in stable
            rows.append(dict(model=model, seed=seed, env_id=i, raw_stable=i in stable, **t))
    assert len(rows) == 39
    return rows


def summarize(directory, previous):
    recovery = {}
    long_rows = []
    for model in ("base", "low", "new", "expert"):
        rows = recovery_rows(directory, previous, model)
        long_rows.extend(rows)
        result = dict(episodes=len(rows), first_cmd_open=sum(r["open_cmd"] == 0 for r in rows),
                      opened_first_half_second=sum(r["physical_open"] is not None and r["physical_open"] < 25 for r in rows),
                      stable=sum(r["raw_stable"] for r in rows))
        for stage in ("open_cmd", "physical_open", "retract", "rim_after_open", "rim_after_retract",
                      "contact_after_rim", "stable_after_contact"):
            times = [r[stage] for r in rows if r[stage] is not None]
            # Commands are issued at the beginning, physical events measured at the end of a 20 ms step.
            seconds = (median(times) + int(stage != "open_cmd")) * .02 if times else None
            result[stage] = dict(n=len(times), median_s=seconds)
        recovery[model] = result

    normal, layouts = {}, {}
    for name, folder in (("base", previous / "base_default"), ("low", previous / "low_default"),
                         ("new", directory / "new_default")):
        rows, per_seed = {}, []
        for seed in (10121, 10122):
            run = read(folder / f"seed{seed}.json")
            assert run["layout"] == layouts.setdefault(seed, run["layout"])
            assert {r["env_id"] for r in run["scenes"]} == set(range(64))
            assert sum(r["stable"] for r in run["scenes"]) == run["stable_lift"]
            per_seed.append(run["stable_lift"])
            rows.update({(seed, r["env_id"]): r for r in run["scenes"]})
        successes = {i for i, r in rows.items() if r["stable"]}
        if name == "base":
            base_successes = successes
        distances = [r["rim_at_close_mm"] for r in rows.values() if r["rim_at_close_mm"] is not None]
        contact = [r["max_contact_steps"] for r in rows.values() if r["max_contact_steps"] > 0]
        normal[name] = dict(episodes=len(rows), stable=len(successes), per_seed=per_seed,
                            grasped=len(contact), contact_median_s=median(contact) * .02 if contact else None,
                            lifted=sum(r["max_lift_steps"] > 0 for r in rows.values()),
                            longest_lift_s=max(r["max_lift_steps"] for r in rows.values()) * .02,
                            first_close_mm=median(distances) if distances else None,
                            gained_vs_base=len(successes - base_successes), lost_vs_base=len(base_successes - successes))

    totals = dict(recovery=recovery, default=normal, heldout_onset=read(directory / "onset.json"))
    (directory / "summary.json").write_text(json.dumps(totals, indent=2) + "\n")
    with (directory / "recovery_stages.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(long_rows[0]))
        writer.writeheader()
        writer.writerows(long_rows)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory, args.previous), indent=2))
