"""Learn the placement sequence on physical states reached by the docking policy."""
import torch
from torch import nn
from torch.nn import functional as F


def placement_input(error_xy, plate_z, tcp_z, anchor_z, wrist_error, contact, previous):
    return torch.cat((error_xy, error_xy.norm(dim=-1, keepdim=True), plate_z[:,None],
                      tcp_z[:,None], (anchor_z-tcp_z)[:,None], wrist_error, contact.float(),
                      F.one_hot(previous, 3).float()), 1)


class PlacementPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor([.04,.04,.04,.04,.10,.04,.08,.08,.08,1.,1.,1.,1.,1.]))
        self.phase = nn.Sequential(nn.Linear(5,48), nn.SiLU(), nn.Linear(48,3))
        self.motion = nn.Sequential(nn.Linear(14,96), nn.SiLU(), nn.Linear(96,64), nn.SiLU(), nn.Linear(64,18))

    def forward(self, x):
        y = (x/self.scale).clamp(-15,15)
        logits = self.phase(y[..., [2,3,11,12,13]])
        motions = self.motion(y).reshape(*y.shape[:-1],3,6).tanh()
        return logits, motions

    def commands(self, x):
        logits, motions = self(x)
        phase = logits.argmax(-1)
        action = motions.gather(-2,phase[...,None,None].expand(*phase.shape,1,6)).squeeze(-2)
        grip = torch.where(phase==2,1.,-1.)
        return phase, torch.cat((action,grip[...,None]),-1)
