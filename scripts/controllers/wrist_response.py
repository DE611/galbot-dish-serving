"""Map an observed plate normal to a short wrist pulse using fitted local dynamics."""
import math

import torch
from torch import nn


class WristResponse(nn.Module):
    def __init__(self):
        super().__init__()
        # Change in the two horizontal normal components per normalized XY wrist command.
        self.register_buffer("jacobian",torch.eye(2))

    def commands(self, normal):
        xy = normal[:,:2]
        radius = xy.norm(dim=1,keepdim=True).clamp_min(1e-6)
        target = xy * (math.sin(math.radians(4.0))/radius).clamp(max=1.)
        correction = (target-xy) @ torch.linalg.pinv(self.jacobian).T
        return correction * (.08/correction.norm(dim=1,keepdim=True).clamp_min(.08))
