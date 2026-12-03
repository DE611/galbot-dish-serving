"""Causal grasp-mode inference and a single target pose for mobile serving."""
import math
import torch
from torch import nn

from .rim_anchor import rotate


def wrist_axes(q):
    x = rotate(q, q.new_tensor([1., 0., 0.]))
    y = rotate(q, q.new_tensor([0., 1., 0.]))
    return torch.cat((x, y), -1)


def goal_pose(mode, plate_q, initial_q):
    """Return a world-frame offset from plate center and target wrist X/Y axes."""
    w,x,y,z = plate_q.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y.square()+z.square()))
    spacing = math.tau/16
    angle = yaw + (torch.round((math.pi/2-yaw)/spacing) + (mode==2).long()) * spacing
    radial = torch.stack((angle.cos(),angle.sin(),torch.zeros_like(angle)), -1)
    initial = wrist_axes(initial_q).expand(*radial.shape[:-1], 6)
    hand_y = torch.where(((initial[...,3:]*radial).sum(-1)>0)[...,None], radial, -radial)
    down = radial.new_tensor([0.,0.,-1.]).expand_as(radial)
    axes = torch.where((mode==0)[...,None], initial, torch.cat((down,hand_y),-1))
    offset = .108*radial
    offset[...,2] = .032
    offset = torch.where((mode==0)[...,None], offset.new_tensor([0.,.108,.032]), offset)
    return offset,axes


def selector_inputs(xyz, tcp, wrist, plate_q, fingers, contact, previous_grip):
    offset = xyz + xyz.new_tensor([0.,.108,.032]) - tcp
    normal = rotate(plate_q, xyz.new_tensor([0.,0.,1.]))
    return torch.cat((rotate(wrist,offset,inverse=True), fingers, contact.float(),
                      previous_grip[...,None], xyz[...,2:3], normal[...,2:3]), -1)


class GoalSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(10))
        self.register_buffer("std", torch.ones(10))
        self.gru = nn.GRU(10,32,batch_first=True)
        self.output = nn.Linear(32,2)

    def forward(self, x, hidden=None):
        y, hidden = self.gru((x-self.mean)/self.std, hidden)
        return self.output(y),hidden


def relative_pose(xyz,tcp,wrist,offset,axes):
    return torch.cat([rotate(wrist,v,inverse=True) for v in
                      (xyz+offset-tcp, axes[...,:3],axes[...,3:])],-1)


def rotation_error_deg(pose):
    x,y = pose[...,3:6],pose[...,6:9]
    z = torch.cross(x,y,dim=-1)
    return ((x[...,0]+y[...,1]+z[...,2]-1)/2).clamp(-1,1).acos().rad2deg()


def controller_features(pose,contact,streak,height):
    return torch.cat((pose,contact.float(),streak.clamp(max=24)[...,None]/24,height[...,None]),-1)


def latched_poses(modes,plate_q,initial_q,refresh=None):
    """Batch trace of the same sample-and-hold operation used online."""
    changed = torch.ones_like(modes,dtype=torch.bool)
    changed[1:] = modes[1:] != modes[:-1]
    if refresh is not None:
        changed |= refresh
    last = torch.where(changed,torch.arange(len(modes),device=modes.device),0).cummax(0).values
    off,axes=goal_pose(modes,plate_q,initial_q)
    return off[last],axes[last]
