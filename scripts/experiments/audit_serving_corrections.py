"""Validate expert-only, open-gripper takeover suffixes before mixing them into serving data."""
import argparse
import json
import statistics
from pathlib import Path

import torch


def audit(directory, expected_seeds):
    rows = [r for p in sorted(directory.glob("batch_*.json")) for r in json.loads(p.read_text())]
    assert {r["seed"] for r in rows} == set(expected_seeds)
    chosen = [r for r in rows if r["end_step"] >= 0]
    files = set()
    frames = 0
    for row in chosen:
        path = directory / f"seed{row['seed']}_env{row['env_id']}.pt"
        assert path not in files
        files.add(path)
        ep = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        count = row["end_step"] - row["takeover_step"]
        assert 0 <= row["takeover_step"] < 192 and count > 0
        assert ep["rgb"].shape == (count,192,192,3) and ep["state"].shape == (count,11)
        assert ep["action"].shape == (count,7) and ep["rgb"].dtype == torch.uint8
        assert torch.isfinite(ep["state"]).all() and torch.isfinite(ep["action"]).all()
        assert ep["action"].abs().max() <= 1 and ep["phase"].unique_consecutive().tolist() == [0,1,2,3,4]
        assert torch.equal(ep["action"][:,-1]<0, ep["phase"]>=2)
        assert (ep["state"][0,7:9]>=.0096).all() and not ep["contact"][0].any()
        assert (ep["state"][:,-2:]==ep["state"][0,-2:]).all()
        assert row["initial_xy_mm"]>=12
        assert (ep["contact"].all(-1) & (ep["plate_xyz"][:,2]>=.10)).unfold(0,15,1).all(-1).any()
        assert ep["rgb"][0].max()>ep["rgb"][0].min() and not torch.equal(ep["rgb"][0],ep["rgb"][-1])
        frames += count
    assert chosen and files == set(directory.glob("*.pt"))
    return dict(attempted=len(rows), takeover=sum(r["takeover_step"]>=0 for r in rows), saved=len(chosen),
                frames=frames, initial_xy_mm_median=statistics.median(r["initial_xy_mm"] for r in chosen),
                saved_per_seed={s:sum(r["seed"]==s for r in chosen) for s in expected_seeds})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("seeds",type=int,nargs="+")
    a=p.parse_args()
    print(json.dumps(audit(a.directory,a.seeds),indent=2))
