"""Predict scene-frame chassis velocities for the final approach to table B."""
import torch
from torch import nn


def docking_state(displacement, base_quat, twist, dock_y, dock_x=0.):
    w, x, y, z = base_quat.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    error = torch.stack((dock_x-displacement[..., 0], dock_y-displacement[..., 1], -yaw), -1)
    return torch.cat((error, twist), -1)


class DockingPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor([.10, .30, .20, .16, .24, .18]))
        self.register_buffer("increment", torch.tensor([.012, .012, .015]))
        self.gate = nn.Linear(1, 1)
        self.control = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 64),
                                     nn.SiLU(), nn.Linear(64, 3))

    def selected(self, state):
        return self.gate(state[..., 1:2]).squeeze(-1) >= 0

    def normalized_delta(self, state):
        # At the dock with zero velocity, the commanded increment is exactly zero.
        zero = self.control(state.new_zeros(1, 6))
        return (self.control((state/self.scale).clamp(-12., 12.)) - zero).tanh()

    def commands(self, state):
        return (state[..., 3:] + self.increment*self.normalized_delta(state)).clamp(-.5, .5)
