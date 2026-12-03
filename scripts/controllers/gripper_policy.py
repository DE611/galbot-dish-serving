"""Predict when to specialize the gripper and its open/closed action at each horizon step."""
import torch
from torch import nn

from .contact_policy import HORIZON


def gripper_features(contact, goal_from_plate):
    return torch.cat((contact[..., :6], contact[..., 8:12], contact[..., 13:15], goal_from_plate), -1)


class GripperPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(15))
        self.register_buffer("scale", torch.ones(15))
        self.encoder = nn.Sequential(nn.Linear(15, 64), nn.SiLU())
        self.memory = nn.GRU(64, 48, batch_first=True)
        self.readout = nn.Linear(48, 2 * HORIZON)

    def forward(self, features, hidden=None):
        x = ((features - self.mean) / self.scale).clamp(-10., 10.)
        y, hidden = self.memory(self.encoder(x), hidden)
        return self.readout(y).unflatten(-1, (HORIZON, 2)), hidden

    def compose(self, action, mode, features, hidden):
        logits, hidden = self(features[:, None], hidden)
        specialize, opened = (logits[:, 0] >= 0).unbind(-1)
        # The existing contact head retains its own learned lift and retry commands.
        use = specialize & (mode == 0)
        updated = action.clone()
        updated[:, :, 6] = torch.where(use, opened.to(action.dtype) * 2 - 1, action[:, :, 6])
        return updated, hidden, use, opened
