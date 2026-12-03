"""Plate-local grasp site and frame transforms shared by mobile BC and Isaac."""
import math

import torch


def rotate(quat, vector, *, inverse=False):
    q = torch.nn.functional.normalize(quat, dim=-1)
    axis, vector = torch.broadcast_tensors(-q[..., 1:] if inverse else q[..., 1:], vector)
    cross = 2 * torch.cross(axis, vector, dim=-1)
    return vector + q[..., :1] * cross + torch.cross(axis, cross, dim=-1)


def select_plate_anchor(initial_quat):
    """Choose one of 16 local rim faces toward the expert's +Y approach side."""
    direction = rotate(initial_quat, initial_quat.new_tensor([0., 1., 0.]), inverse=True)
    spacing = math.tau / 16
    angle = (torch.atan2(direction[..., 1], direction[..., 0]) / spacing).round() * spacing
    return torch.stack((.108 * angle.cos(), .108 * angle.sin(), torch.full_like(angle, .032)), dim=-1)


def anchor_target(plate, quat, local_anchor):
    return plate + rotate(quat, local_anchor)


def initial_approach_delta(wrist, plate, tcp):
    """Initial expert approach side on table A, before any regrasp."""
    return rotate(wrist, plate + plate.new_tensor([0., .108, .032]) - tcp, inverse=True)


def contact_streak(contact):
    """Consecutive bilateral observations up to and including each recorded frame."""
    held = contact.bool().all(-1)
    steps = torch.arange(1, len(held) + 1, device=held.device)
    last_open = torch.where(held, 0, steps).cummax(0).values
    return steps - last_open


def grasp_features(wrist, plate_quat, anchor, contact, streak, plate_height):
    """Express the anchor face normal and plate normal in the current TCP frame."""
    radial = anchor.clone()
    radial[..., 2] = 0
    radial = torch.nn.functional.normalize(radial, dim=-1)
    normal = radial.new_tensor([0., 0., 1.])
    hand_radial = rotate(wrist, rotate(plate_quat, radial), inverse=True)
    hand_normal = rotate(wrist, rotate(plate_quat, normal), inverse=True)
    return torch.cat((hand_radial, hand_normal, contact.float(),
                      streak.clamp(max=24).unsqueeze(-1) / 24, plate_height.unsqueeze(-1)), dim=-1)
