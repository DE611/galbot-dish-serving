"""Training-only corrective lift, lower, reopen and withdraw demonstrations."""
import math
import torch


class ContactTeacher:
    def __init__(self, tcp, height):
        self.phase = torch.zeros_like(height,dtype=torch.long)
        self.elapsed = torch.zeros_like(self.phase)
        self.bad = torch.zeros_like(self.phase)
        self.support = torch.zeros_like(self.phase)
        self.level = torch.zeros_like(self.phase)
        self.lock = torch.zeros_like(tcp)
        self.previous_height = height.clone()

    def apply(self, native, tcp, height, normal_z, consecutive, contact, alive, dt):
        phase = self.phase
        enter = alive & (phase==0) & (consecutive>=24) & (height<.04)
        self.lock[enter] = tcp[enter]
        phase[enter] = 1
        self.bad = torch.where((phase==1)&(height>.012)&(normal_z<math.cos(math.radians(5))), self.bad+1, 0)
        self.level = torch.where((phase==1)&(height>=.10)&(normal_z>=math.cos(math.radians(5)))&contact.all(1),self.level+1,0)
        # After a successful lift let the free policy handle transport.
        phase[self.level>=15] = 5
        phase[(phase==1)&(self.bad>=8)] = 2
        supported = (height.abs()<.005)&(normal_z>math.cos(math.radians(3)))&((height-self.previous_height).abs()<.02*dt)
        self.support = torch.where((phase==2)&supported,self.support+1,0)
        phase[self.support>=5] = 3
        self.elapsed = torch.where(phase==3,self.elapsed+1,0)
        phase[(phase==3)&(self.elapsed>20)] = 4
        phase[(phase==4)&(tcp[:,2]>.125)&~contact.any(1)] = 0
        self.previous_height = height.clone()
        active = alive & (phase>=1)&(phase<=4)
        target = self.lock.clone()
        target[:,2] += .127*((phase==1)|(phase==4)).float()
        delta = target-tcp
        caps = native.new_tensor([0.,.015,.009,.006,.012,0.])
        move = (delta*(caps[phase]/delta.norm(dim=1).clamp_min(1e-6)).clamp_max(1)[:,None]/.01).clamp(-1,1)
        command = torch.zeros_like(native)
        command[:,:3] = move
        command[:,6] = torch.where(phase<=2,-1.,1.)
        return torch.where(active[:,None],command,native), torch.where(active,phase,0)
