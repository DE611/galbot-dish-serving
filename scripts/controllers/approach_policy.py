"""A learned pregrasp translation policy and base motion probability for SmolVLA."""
import torch
from torch import nn

HORIZON = 8


def approach_geometry(direct, selected):
    return torch.cat((direct, selected, direct[:, :2].norm(dim=1, keepdim=True),
                      selected[:, :2].norm(dim=1, keepdim=True)), dim=1)


class ApproachPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(36))
        self.register_buffer("scale", torch.ones(36))
        self.translation = nn.Sequential(nn.Linear(8, 128), nn.SiLU(), nn.Linear(128, 128),
                                         nn.SiLU(), nn.Linear(128, HORIZON*3))
        self.gates = nn.Sequential(nn.Linear(36, 128), nn.SiLU(), nn.Linear(128, 96),
                                   nn.SiLU(), nn.Linear(96, HORIZON*2))

    def arm_actions(self, geometry):
        normalized = (geometry-self.mean[-8:])/self.scale[-8:]
        return self.translation(normalized).reshape(-1, HORIZON, 3).tanh()

    def forward(self, state, geometry):
        normalized = (torch.cat((state, geometry), dim=1)-self.mean)/self.scale
        logits = self.gates(normalized).reshape(-1, HORIZON, 2)
        return self.arm_actions(geometry), logits

    def compose(self, native, state, geometry):
        translation, logits = self(state, geometry)
        probabilities = logits.sigmoid()
        approach, drive = probabilities.split(1, dim=2)
        combined = torch.cat((torch.lerp(native[:, :, :3], translation, approach), native[:, :, 3:7],
                              native[:, :, 7:10] * drive), dim=2)
        return combined, probabilities
