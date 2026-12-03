"""Diagnostic traces and two-camera videos from mobile serving evaluations."""

import math

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch


class ApproachTrace:
    def __init__(self):
        self.samples = {}

    def record(self, **signals):
        # Isaac reuses its buffers, so take a snapshot before the next command.
        for key, value in signals.items():
            self.samples.setdefault(key, []).append(value.clone())

    def save(self, path):
        arrays = {key: torch.stack(values).cpu().numpy() for key, values in self.samples.items()}
        np.savez_compressed(path, **arrays)


class ServingVideo:
    stride = 4

    def __init__(self, dt):
        self.dt = dt
        self.frames = []

    def capture(self, step, scene, height, normal_z, progress):
        if step % self.stride:
            return
        wide = scene["overview"].data.output["rgb"][..., :3]
        hand = scene["lift_camera"].data.output["rgb"][..., :3]
        tilt = torch.acos(normal_z.clamp(-1, 1)).rad2deg()
        telemetry = torch.stack((100 * height, tilt, progress), dim=1)
        self.frames.append((wide.cpu(), hand.cpu(), telemetry.cpu()))

    def _write(self, path, index, length):
        font = ImageFont.load_default(size=17)
        with imageio.get_writer(path, fps=1 / (self.stride * self.dt), codec="libx264", macro_block_size=1) as out:
            for j, (overview, hand, telemetry) in enumerate(self.frames[:math.ceil(length / self.stride)]):
                canvas = Image.new("RGB", (768, 352), (23, 29, 36))
                canvas.paste(Image.fromarray(overview[index].numpy()), (0, 0))
                canvas.paste(Image.fromarray(hand[index].numpy()).resize((274, 274)), (488, 20))
                h, tilt, y = telemetry[index].tolist()
                caption = f"{j * self.stride * self.dt:.2f}s    Plate {h:.1f} cm    Tilt {tilt:.1f} deg    Base travel {y:.2f} m"
                ImageDraw.Draw(canvas).text((8, 325), caption, font=font)
                out.append_data(np.asarray(canvas))

    def save(self, directory, name, rows):
        served = [row for row in rows if row["milestones"]["env_served"] >= 0]
        for row in served:
            label = "strict_success" if row["milestones"]["strict_served"] >= 0 else "placed"
            path = directory / f"{name}_env{row['env_id']}_{label}.mp4"
            self._write(path, row["env_id"], row["steps"])
            row["video"] = path.name

        if not served:
            # Keep one diagnostic example when none of the episodes reached the table.
            row = max(rows, key=lambda r: (
                sum(step >= 0 for step in r["milestones"].values()),
                r["peak_held_cm"],
                -r["min_rim_mm"],
            ))
            path = directory / f"{name}_env{row['env_id']}_incomplete.mp4"
            self._write(path, row["env_id"], row["steps"])
            row["diagnostic_video"] = path.name
