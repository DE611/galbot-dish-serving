"""Training-only feedback labels for a grasp acquired by the acting model."""
import torch


def correct(x):
    distance, height = x[:,2], x[:,3]
    previous = x[:,11:14].argmax(1)
    phase = torch.where((previous==0)&(distance<.009), 1, previous)
    phase = torch.where((phase==1)&(distance<.018)&(height<.008), 2, phase)
    # Keep tracking the plate center during descent. Retract vertically after release.
    xy = torch.where((phase==2)[:,None],0.,x[:,:2]/.01)
    xy = xy * (.72 / xy.norm(dim=1, keepdim=True).clamp_min(.72))
    vertical = torch.where(phase==1,.001-height,x[:,5]+.002)/.01
    vertical = vertical.clamp(-.65,.65)
    wrist = (x[:,6:9]/.05).clamp(-.6,.6)
    grip = torch.where(phase==2,1.,-1.)
    return phase, torch.cat((xy,vertical[:,None],wrist,grip[:,None]),1)
