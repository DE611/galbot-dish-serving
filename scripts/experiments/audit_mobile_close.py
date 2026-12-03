"""Index only expert suffixes following applied, contact-free early close commands."""
import argparse
import json
import math
from pathlib import Path

import torch


def audit(root):
    clips = []
    counts = []
    filtered = {"gripper_motion": 0, "base_outside_A": 0}
    for batch in sorted(root.glob("policy*_scene*.json")):
        result = json.loads(batch.read_text())
        counts.append(dict(scene=result["scene_seed"], policy=result["train_seed"],
                           episodes=len(result["rows"]), **result["counts"]))
        for r in result["rows"]:
            if not r["recovered"]:
                continue
            path = Path(batch.stem) / f"env{r['env_id']}.pt"
            ep = torch.load(root/path, mmap=True, weights_only=True)
            a, b = r["takeover"], r["level_lift"]
            assert ep["phase"][:a].eq(11).all() and a >= 3
            assert ep["action"][a-3:a, 6].lt(0).all() and not ep["contact"][a-3:a+1].any()
            assert r["trigger_error_m"] > .02
            assert ep["phase"][a:a+16].eq(12).all() and ep["action"][a:a+16, 6].gt(0).all()
            close = int((ep["phase"][a:b] == 2).nonzero()[0]) + a
            assert ep["action"][close, 6] < 0
            stable = slice(b-14, b+1)
            assert ep["contact"][stable].all() and ep["plate_xyz"][stable, 2].ge(.10).all()
            assert ep["normal_z"][stable].ge(math.cos(math.radians(5))).all()
            at_a = (ep["base_xyz"][stable, :2]-ep["base_xyz"][0, :2]).norm(dim=1).lt(.08).all()
            # These two prismatic joints each open to 12 mm.
            fingers = ep["joints"][:, -2:]
            if not (fingers[a].lt(.005).all() and fingers[a+15].gt(.010).all()):
                filtered["gripper_motion"] += 1
                continue
            if not at_a:
                filtered["base_outside_A"] += 1
                continue
            clips.append(dict(file=str(path), seed=r["seed"], env_id=r["env_id"],
                              start_frame=a, stop_frame_exclusive=b, close_frame=close))
    if not clips:
        raise ValueError(f"No verified expert corrections at A in {counts}")
    (root/"train_clips.json").write_text(json.dumps(clips, indent=2)+"\n")
    print(json.dumps(dict(batches=counts, filtered=filtered, verified=len(clips), frames=sum(c["stop_frame_exclusive"]-c["start_frame"] for c in clips)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
