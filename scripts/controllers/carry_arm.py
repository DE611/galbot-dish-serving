"""Learn phase selection and three fast physical feedback channels for level carry."""
import torch
from torch import nn

from .rim_anchor import rotate


CHANNELS = [2, 3, 4]


def features(contact, wrist, plate, twist, to_destination):
    # The gate sees transport progress and support; the feedback controller sees signed tilt.
    gate = torch.cat((contact[..., 3:5], contact[..., 8:11], contact[..., 13:15], twist,
                      to_destination[..., :2].norm(dim=-1, keepdim=True)), -1)
    down = rotate(wrist, wrist.new_tensor([1., 0., 0.]))
    normal = rotate(plate, plate.new_tensor([0., 0., 1.]))
    arm = torch.cat((contact[..., 3:5], down, normal, twist), -1)
    return gate, arm


class CarryArm(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ("gate", "arm"):
            self.register_buffer(name+"_mean", torch.zeros(11))
            self.register_buffer(name+"_scale", torch.ones(11))
        self.phase = nn.Sequential(nn.Linear(11, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))
        self.control = nn.Sequential(nn.Linear(11, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3))

    def gate(self, x):
        return self.phase(((x-self.gate_mean)/self.gate_scale).clamp(-12, 12)).squeeze(-1)

    def commands(self, x):
        return self.control(((x-self.arm_mean)/self.arm_scale).clamp(-12, 12)).tanh()
