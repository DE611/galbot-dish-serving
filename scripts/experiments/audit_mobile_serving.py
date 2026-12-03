"""Audit paired mobile serving trials on CPU and render a recorded two-camera episode."""
import argparse
import json
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def recovery_window(ep, tilt):
    """Return a verified training suffix, starting when the expert lowers the plate."""
    phase = ep["phase"]
    starts = ((phase == 8) & (phase.roll(1) != 8)).nonzero().flatten()
    if not len(starts) or not ep["result"]["strict_served"]:
        return None
    start = int(starts[-1])
    cursor = start
    events = {}
    for code in (8, 9, 10, 0, 1, 2, 3, 4, 5, 6, 7):
        match = (phase[cursor:] == code).nonzero().flatten()
        if not len(match):
            return None
        cursor += int(match[0])
        events[ep["phase_names"][code]] = cursor
    opened = events["open_on_A"]
    pinch = events["pinch"]
    drive = events["drive"]
    p = ep["plate_xyz"][opened:pinch]
    # The last frames of the open interval must provide positive evidence that
    # the hand left a level, supported plate on A before the next pinch.
    free = ~ep["contact"][opened:pinch].any(dim=1)
    on_a = ((p[:, 0] - .1).abs() < .35) & ((p[:, 1] - .26).abs() < .31)
    level_on_table = on_a & (p[:, 2].abs() < .005) & (tilt[opened:pinch] < 3)
    open_on_table = free & level_on_table & (ep["action"][opened:pinch, 6] > 0)
    clear = events["approach_A"]
    stable_lift = slice(drive - 14, drive + 1)
    if not (bool(open_on_table.any()) and bool(ep["action"][start:opened, 6].lt(0).all())
            and bool(ep["action"][opened:pinch, 6].gt(0).all())
            and float(ep["tcp_xyz"][clear, 2] - ep["plate_xyz"][clear, 2]) > .12
            and bool(ep["base_command"][start:drive].abs().max() < 1e-6)
            and bool(ep["contact"][stable_lift].all())
            and bool(ep["plate_xyz"][stable_lift, 2].ge(.10).all())
            and bool(tilt[stable_lift].le(5).all())):
        return None
    return dict(start_frame=start, stop_frame_exclusive=len(phase), phase_start_frames=events,
                tilt_at_trigger_deg=float(tilt[start]), open_unheld_on_table_frames=int(open_on_table.sum()),
                tilt_at_departure_deg=float(tilt[drive]))


def audit(path):
    ep = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    phase = ep["phase"]
    base = ep["base_xyz"]
    plate = ep["plate_xyz"]
    goal = ep["goal_local_xyz"]
    distance = torch.linalg.vector_norm(plate[:, :2] - goal[:2], dim=1)
    tilt = torch.acos(ep["normal_z"].clamp(-1, 1)).rad2deg()
    speed = torch.linalg.vector_norm(ep["base_measured_twist"][:, :2], dim=1)
    contact = ep["contact"].all(dim=1)
    drive = phase == 4
    # Independent coordinate check. A fixed goal must be reconstructible from each moving-base observation.
    quat = ep["base_quat"]
    vector = ep["goal_in_base"]
    cross = 2 * torch.cross(quat[:, 1:], vector, dim=-1)
    world_goal = base + vector + quat[:, :1] * cross + torch.cross(quat[:, 1:], cross, dim=-1)
    row = dict(ep["result"], file=str(path), initial_plate_xyz=plate[0].tolist(),
               goal_xyz=goal.tolist(), goal_reconstruction_max_mm=float((world_goal-goal).norm(dim=1).max()*1000),
               final_target_error_cm=float(distance[-1]*100), final_tilt_deg=float(tilt[-1]),
               grasped=bool((phase >= 3).any()), high_lift=bool(drive.any()),
               duration_s=len(phase)*ep["dt"], driving_segments={})
    arrival = ((phase >= 5) & (phase <= 7)).nonzero().flatten()
    if len(arrival):
        t = int(arrival[0])
        row.update(arrival_speed_mps=float(speed[t]), plate_displacement_at_dock_m=float((plate[t, :2]-plate[0, :2]).norm()))
    lift = phase == 3
    if lift.any():
        row["lift_peak_height_cm"] = float(100 * plate[lift, 2].max())
        row["lift_peak_tilt_deg"] = float(tilt[lift].max())
    if drive.any():
        row["drive_height10_fraction"] = float((plate[drive, 2] >= .10).float().mean())
    u = ep["route_fraction"]
    for name, mask in (("acceleration", u < 1/3), ("middle", (u >= 1/3) & (u < 2/3)), ("braking", u >= 2/3)):
        samples = mask & drive
        if samples.any():
            row["driving_segments"][name] = dict(
                frames=int(samples.sum()), max_speed_mps=float(speed[samples].max()),
                min_height_cm=float(100*plate[samples, 2].min()), peak_tilt_deg=float(tilt[samples].max()),
                contact_fraction=float(contact[samples].float().mean()))
    if "regrasp_attempts" in row:
        row["verified_recovery_suffix"] = recovery_window(ep, tilt)
    return row


def write_training_index(path, trials):
    """Index contiguous observation/action pairs. Paths resolve beside the JSON file."""
    clips = []
    for row in trials:
        if not row.get("strict_served"):
            continue
        window = row["verified_recovery_suffix"]
        if row["regrasp_attempts"] and window is None:
            continue
        clips.append(dict(
            file=os.path.relpath(row["file"], path.parent), seed=row["seed"], env_id=row["env_id"],
            profile=row["profile"], kind="recovery" if window else "direct",
            start_frame=window["start_frame"] if window else 0, stop_frame_exclusive=row["frames"]))
    path.write_text(json.dumps(clips, indent=2) + "\n")


def render(path, out):
    ep = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    frames = ep["overview_rgb_25hz"]
    names = ("Approach A", "Descend to rim", "Close gripper", "Lift plate", "Carry A to B",
             "Align at B", "Lower at B", "Release at B", "Return plate to A", "Open on A", "Clear rim on A")
    font = ImageFont.load_default(size=17)
    with imageio.get_writer(out, fps=1/(2*ep["dt"]), codec="libx264", macro_block_size=1) as writer:
        for i, wide in enumerate(frames):
            t = i * 2
            canvas = Image.new("RGB", (912, 432), (23, 29, 36))
            canvas.paste(Image.fromarray(wide.numpy()).resize((552, 368)), (0, 30))
            close = Image.fromarray(ep["rgb"][t].numpy())
            canvas.paste(close.resize((352, 352)), (556, 38))
            d = ImageDraw.Draw(canvas)
            d.text((12, 5), "World camera   |   A: tan table    B: blue table", font=font)
            d.text((566, 5), "Chassis-mounted camera", font=font)
            progress = ep["base_xyz"][0, 1] - ep["base_xyz"][t, 1]
            height = ep["plate_xyz"][t, 2] * 100
            tilt = torch.acos(ep["normal_z"][t].clamp(-1, 1)).rad2deg()
            d.text((12, 405), f'{t*ep["dt"]:4.1f}s    {names[int(ep["phase"][t])]}     '
                   f'Base travel {progress:.2f} m     Plate height {height:.1f} cm     Tilt {tilt:.1f} deg', font=font)
            writer.append_data(np.asarray(canvas))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--video", type=Path, help="Render a verified recovery if available, otherwise the first qualifying serve.")
    parser.add_argument("--training-index", type=Path, help="Write direct and verified recovery clips from strict passes.")
    args = parser.parse_args()
    trials = [audit(path) for path in args.episodes]
    args.out.write_text(json.dumps(trials, indent=2) + "\n")
    if args.training_index:
        write_training_index(args.training_index, trials)
    if args.video:
        candidates = [row for row in trials if row.get("verified_recovery_suffix")]
        if not candidates:
            candidates = [row for row in trials if row.get("strict_served", row["quality_served"])]
        if not candidates:
            parser.error("No qualifying episode is available to render.")
        render(Path(candidates[0]["file"]), args.video)
