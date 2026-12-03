"""Learn a contact-conditioned handoff from corrected policy trajectories."""
import torch
from torch import nn

HORIZON = 8
LABELS = ("delegate", "lift", "lower", "open", "withdraw")


class ContactPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(15))
        self.register_buffer("scale",torch.ones(15))
        self.gru = nn.GRU(15,64,batch_first=True)
        self.classes = nn.Linear(64,HORIZON*len(LABELS))
        self.controls = nn.Sequential(nn.Linear(64,96),nn.SiLU(),
                                      nn.Linear(96,HORIZON*(len(LABELS)-1)*4))

    def forward(self, features, hidden=None):
        y,hidden = self.gru(((features-self.mean)/self.scale).clamp(-12.,12.),hidden)
        logits = self.classes(y).unflatten(-1,(HORIZON,len(LABELS)))
        commands = self.controls(y).tanh().unflatten(-1,(HORIZON,len(LABELS)-1,4))
        return logits,commands,hidden

    def compose(self, native, features, hidden):
        logits,commands,hidden = self(features[:,None],hidden)
        mode = logits[:,0].argmax(-1)
        index = (mode-1).clamp_min(0)[:,:,None,None].expand(-1,-1,1,4)
        chosen = commands[:,0].gather(2,index).squeeze(2)
        # Corrective demonstrations hold wrist and chassis still while lifting or releasing.
        correction = torch.zeros_like(native)
        correction[:,:,:3] = chosen[:,:,:3]
        correction[:,:,6] = chosen[:,:,3]
        return torch.where((mode==0)[:,:,None],native,correction),mode,hidden
