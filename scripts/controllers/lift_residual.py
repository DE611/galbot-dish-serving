"""Lift-stage policy for height, signed wrist tilt and optional retention of a closed grasp."""
import torch
from torch import nn
from .serving_residual import FinalServingResidual


class LiftResidual(nn.Module):
    channels = (2,3,4)
    @staticmethod
    def compose_command(action,delta):
        # A sampled close correction can veto an open command during the gated phase.
        delta=delta.clone()
        delta[:,6]=torch.where(action[:,6]>=0,delta[:,6],0.)
        return FinalServingResidual.compose_command(action,delta)

    def __init__(self):
        super().__init__()
        self.mean = nn.Linear(15,4)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        self.register_buffer("limit",torch.tensor([1.4,.12,.12]))
        self.sigma = .55

    def inputs(self,height,normal_xy,normal_rate,contact,action,streak):
        # Signed normal components are roughly one unit at the five-degree tolerance.
        return torch.column_stack(((height-.10)/.10,normal_xy/.0872,normal_rate/.8,
                                   contact[:,11]/.25,contact[:,8:10],contact[:,12],
                                   streak/15,contact[:,13:15].norm(dim=1)/.08,
                                   action[:,self.channels],action[:,6])).clamp(-4,4)

    def distribution(self,x):
        return torch.distributions.Independent(torch.distributions.Normal(self.mean(x),self.sigma),1)

    def correction(self,x,generator):
        latent=self.mean(x)
        if generator is not None:
            latent=latent+self.sigma*torch.randn(latent.shape,device=x.device,generator=generator)
        delta=x.new_zeros((len(x),10))
        delta[:,self.channels]=self.limit*latent[:,:3].tanh()
        delta[:,6]=-2.*(latent[:,3]>.10).to(x.dtype)
        return delta,latent
