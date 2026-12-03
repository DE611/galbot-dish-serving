"""Verify saved full-serving episodes and score every attempted scene, including failures."""
import argparse
import json
from pathlib import Path
import statistics

import torch


def audit(directory):
    rows = [row for path in sorted(directory.glob("batch_*.json")) for row in json.loads(path.read_text())]
    expected = set()
    lengths, first_close, close_mm, tilts = [], [], [], []
    carry_cm, movement_error, goal_positions = [], [], []
    directions = {str((x, y)): 0 for x in (-1, 1) for y in (-1, 1)}
    frames = 0
    for row in rows:
        events = row["events"]
        if events["served"] < 0:
            continue
        path = directory / f"seed{row['seed']}_env{row['env_id']}.pt"
        if path in expected:
            raise ValueError(f"Duplicate scene {path}")
        expected.add(path)
        ep = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
        t = row["frames"]
        assert sorted(events.values()) == list(events.values()) and min(events.values()) >= 0, path
        assert ep["events"] == events and events["served"] == t - 1, path
        assert ep["rgb"].shape == (t, 192, 192, 3) and ep["rgb"].dtype == torch.uint8, path
        assert ep["state"].shape == (t, 11) and ep["action"].shape == (t, 7), path
        for key in ("state", "action", "tcp_xyz", "plate_xyz", "normal_z"):
            assert torch.isfinite(ep[key]).all(), (path, key)
        assert (ep["state"][:, -2:] == torch.tensor(row["goal_xy_base"])).all(), path
        assert (ep["action"].abs() <= 1).all(), path
        assert ep["phase"].unique_consecutive().tolist() == list(range(7)), path
        assert torch.equal(ep["action"][:, -1] < 0, (ep["phase"] >= 2) & (ep["phase"] < 6)), path
        ci = row["close_step"]
        assert ci == int(torch.where(ep["action"][:, -1] < 0)[0][0]), path
        assert 0 <= row["close_distance_mm"] <= 3.501, path
        # Use physical pre-action states to independently confirm the recorded lift.
        at = events["stable_lift"]
        window = slice(at - 14, at + 1)
        assert at >= 14 and ep["contact"][window].all() and (ep["plate_xyz"][window, 2] > 0.04).all(), path
        for frame in (0, ci, events["near_goal"], t-1):
            image = ep["rgb"][frame, ::4, ::4]
            assert image.max() > image.min(), (path, frame)
        assert not torch.equal(ep["rgb"][0], ep["rgb"][events["near_goal"]]), path
        lengths.append(t)
        frames += t
        first_close.append(ci)
        close_mm.append(row["close_distance_mm"])
        tilts.append(row["max_carry_tilt_deg"])
        goal_positions.append(row["goal_xy_base"])
        displacement = ep["plate_xyz"][-1, :2] - ep["plate_xyz"][0, :2]
        carry_cm.append(100 * displacement.norm().item())
        required = torch.tensor(row["required_xy"])
        actual = torch.tensor(row["actual_xy_at_close"])
        movement_error.append(1000 * (required - actual).norm().item())
        directions[str(tuple(1 if x >= 0 else -1 for x in row["required_xy"]))] += 1
    assert expected == set(directory.glob("*.pt")), "Saved episodes and batch reports differ"
    keys = list(rows[0]["events"])
    counts = {key: sum(row["events"][key] >= 0 for row in rows) for key in keys}
    if all("level_near_goal_step" in row for row in rows):
        counts["level_near_goal"] = sum(row["level_near_goal_step"] >= 0 for row in rows)
    return dict(attempted=len(rows), saved=len(expected), frames=frames, stages=counts,
                percent={k: round(100*v/len(rows), 2) for k,v in counts.items()},
                seeds=sorted({r["seed"] for r in rows}),
                length_range=[min(lengths), max(lengths)] if lengths else [],
                close_step_range=[min(first_close), max(first_close)] if first_close else [],
                close_mm_median=statistics.median(close_mm) if close_mm else None,
                max_carry_tilt_deg_median=statistics.median(tilts) if tilts else None,
                required_xy_mm_range=[[round(1000*fn(r["required_xy"][i] for r in rows), 1) for fn in (min,max)] for i in (0,1)],
                saved_xy_direction_counts=directions,
                saved_goal_xy_base_m_range=[[fn(g[i] for g in goal_positions) for fn in (min, max)]
                                            for i in (0, 1)] if goal_positions else [],
                approach_xy_error_mm_median=statistics.median(movement_error) if movement_error else None,
                plate_displacement_cm_median=statistics.median(carry_cm) if carry_cm else None,
                bytes=sum(p.stat().st_size for p in expected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--splits", nargs="+", default=["train", "valid"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = {s: audit(args.root / s) for s in args.splits}
    seeds = [seed for value in report.values() for seed in value["seeds"]]
    assert len(set(seeds)) == len(seeds), "Seed leakage across splits"
    print(json.dumps(report, indent=2))
