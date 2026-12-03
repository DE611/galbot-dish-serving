"""Bounded stochastic corrections to a frozen mobile serving action chunk."""
import torch
from torch import nn


class ServingResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = nn.Linear(25, 10)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        self.register_buffer("limit", torch.tensor([.20, .20, .20, .12, .12, .12, .50, .12, .12, .12]))
        self.sigma = .35

    def inputs(self, state, stats, action):
        normalized = (state - stats["state_mean"]) / stats["state_std"]
        return torch.cat((normalized.clamp(-5, 5), action.clamp(-1, 1).mean(1)), dim=-1)

    def distribution(self, features):
        return torch.distributions.Independent(torch.distributions.Normal(self.mean(features), self.sigma), 1)

    def apply_chunk(self, action, features, generator):
        latent = self.mean(features)
        if generator is not None:
            noise = torch.randn(latent.shape, device=latent.device, generator=generator)
            latent = latent + self.sigma * noise
        return action + (self.limit * latent.tanh())[:, None, :], latent


class FinalServingResidual(ServingResidual):
    """Small chunk-level corrections after wrist, placement, and docking control."""
    def __init__(self):
        super().__init__()
        self.limit.copy_(torch.tensor([.06, .06, .06, .04, .04, .04, .12, .04, .04, .04]))

    def correction(self, features, generator):
        latent = self.mean(features)
        if generator is not None:
            latent = latent + self.sigma * torch.randn(latent.shape, device=latent.device, generator=generator)
        return self.limit * latent.tanh(), latent

    @staticmethod
    def compose_command(action, delta):
        # Never clip a legacy command just because a zero residual has been attached.
        lower = (-1 - action).clamp_max(0)
        upper = (1 - action).clamp_min(0)
        return action + delta.clamp(min=lower, max=upper)
