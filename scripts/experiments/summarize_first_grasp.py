"""Pair first-episode IK and learned-policy trajectories by layout and environment ID."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def number(x):
    return round(float(x), 2)


def median(values):
    return number(np.median(values)) if len(values) else None


def stable(x):
    return len(x) >= 15 and bool(np.lib.stride_tricks.sliding_window_view(x, 15).all(-1).any())


def scenes(trace, seed):
    closed = trace["action"][:, :, -1] < 0
    alive, contact, lifted = (trace[k] for k in ("alive", "contact", "lifted"))
    fixed, rim = trace["teacher_delta_mm"], trace["rim_delta_mm"]
    distance = np.linalg.norm(rim, axis=-1)
    rows = []
    for i in range(closed.shape[1]):
        eligible = alive[:, i]
        indices = np.flatnonzero(eligible & closed[:, i])
        r = dict(seed=seed, env_id=i, first=None, near=None, xy=None, z=None, teacher_xy=None,
                 min_pre=None, span=None, contact_first=None, sustained_step=None, sustained_mm=None,
                 contact_267=bool(contact[:267, i].any()), stable_267=stable(lifted[:267, i]),
                 stable_full=stable(lifted[:, i]))
        if indices.size:
            start = int(indices[0])
            released = np.flatnonzero(~(closed[start:, i] & eligible[start:]))
            end = start + int(released[0]) if released.size else len(eligible)
            r.update(first=start, near=number(distance[start, i]), xy=number(np.linalg.norm(rim[start, i, :2])),
                     z=number(rim[start, i, 2]), teacher_xy=number(np.linalg.norm(fixed[start, i, :2])),
                     min_pre=number(distance[:start+1, i].min()), span=end-start,
                     contact_first=bool(contact[start:end, i].any()))
        runs = np.lib.stride_tricks.sliding_window_view(eligible & closed[:, i], 5).all(-1)
        sustained = np.flatnonzero(runs)
        if sustained.size:
            k = int(sustained[0])
            r.update(sustained_step=k, sustained_mm=number(distance[k, i]))
        rows.append(r)
    return rows


def summary(directory):
    rows = []
    totals = {}
    trajectories = {}
    placements = {}
    for name in ("expert", "base"):
        own = []
        snapshots = {}
        positions, displacements, offsets = [], [], []
        for seed in (10121, 10122):
            p = directory / name / f"seed{seed}.npz"
            with np.load(p) as trace, np.load(directory / "expert" / p.name) as expert:
                assert trace["layout"].item() == expert["layout"].item()
                assert abs(float(trace["dt"]) - .02) < 1e-7
                assert trace["alive"].shape[1] == 64 and trace["alive"].shape[0] >= 267
                np.testing.assert_allclose(trace["teacher_delta_mm"][0], expert["teacher_delta_mm"][0], atol=.01)
                own.extend(scenes(trace, seed))
                mask = trace["alive"][60]
                start = trace["teacher_delta_mm"][0, mask, :2]
                positions.extend(-start)
                displacements.extend(trace["teacher_delta_mm"][60, mask, :2] - start)
                delta = trace["teacher_delta_mm"][:156].copy()
                delta[~trace["alive"][:156]] = np.nan
                offsets.append(np.linalg.norm(delta[:, :, :2], axis=-1))
                for t in (0, 30, 60, 96, 128, 154, 155):
                    delta = trace["teacher_delta_mm"][t, trace["alive"][t]]
                    snapshots.setdefault(t, []).extend(delta.tolist())
        rows.extend(dict(model=name, **r) for r in own)
        first = [r for r in own if r["first"] is not None]
        q = {k: median([r[k] for r in first]) for k in ("first","near","xy","z","teacher_xy","min_pre","span")}
        q.update(scenes=len(own), closed=len(first), first_early=sum(r["first"] < 155 for r in first),
                 first_8mm=sum(r["near"] <= 8 for r in first), pre_8mm=sum(r["min_pre"] <= 8 for r in first),
                 first_contact=sum(r["contact_first"] for r in first),
                 first_above_8mm=sum(r["z"] > 8 for r in first), first_xy_over_8mm=sum(r["xy"] > 8 for r in first),
                 early_and_far=sum(r["first"] < 155 and r["near"] > 8 for r in first),
                 contact_267=sum(r["contact_267"] for r in own),stable_267=sum(r["stable_267"] for r in own),
                 stable_full=sum(r["stable_full"] for r in own))
        sustained = [r for r in own if r["sustained_step"] is not None]
        q["sustained_5"] = dict(n=len(sustained), step=median([r["sustained_step"] for r in sustained]),
                                distance_mm=median([r["sustained_mm"] for r in sustained]),
                                within_8mm=sum(r["sustained_mm"] <= 8 for r in sustained))
        q["snapshots"] = {}
        for t, snapshot in snapshots.items():
            d = np.array(snapshot)
            q["snapshots"][t] = dict(n=len(d), teacher_xy=median(np.linalg.norm(d[:, :2], axis=1)),
                                      teacher_z=median(d[:, 2]))
        trajectories[name] = np.concatenate(offsets, axis=1)
        placements[name] = (np.array(positions), np.array(displacements))
        pos, moved = placements[name]
        q["xy_slope_at_60"] = [number(np.polyfit(pos[:, i], moved[:, i], 1)[0]) for i in (0, 1)]
        totals[name] = q
    with (directory / "scenes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory / "comparison.json").write_text(json.dumps(totals, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for name, label, color in (("expert", "IK expert", "#237B6C"), ("base", "SmolVLA", "#964428")):
        d = trajectories[name]
        t = np.arange(len(d)) * .02
        axes[0].plot(t, np.nanmedian(d, axis=1), label=label, color=color)
        low, high = np.nanpercentile(d, [25, 75], axis=1)
        axes[0].fill_between(t, low, high, color=color, alpha=.15)
        pos, moved = placements[name]
        axes[1].scatter(pos[:, 0], moved[:, 0], s=9, alpha=.55, color=color, label=label)
    axes[0].axvline(1.2, color="0.5", ls=":", lw=1)
    axes[0].set(xlabel="Time from reset (s)", ylabel="Horizontal error to expert target (mm)",
                title="Approach and descent (median, IQR)")
    axes[1].axline((0, 0), slope=1, color="0.5", ls=":", lw=1)
    axes[1].set(xlabel="Required X motion (mm)", ylabel="Executed X motion (mm)",
                title="Response to plate placement at 1.2 s")
    for axis in axes:
        axis.legend(frameon=False)
    fig.savefig(directory / "approach.png", dpi=180)
    plt.close(fig)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summary(args.directory), indent=2))
