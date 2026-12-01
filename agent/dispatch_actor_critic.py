"""Action-set actor–critic for a variable number of legal scheduling commitments."""
import math
import numpy as np
import torch
from torch import nn

from agent.recourse_features import FEATURE_DIM, PRIOR_INDEX, encode_public
from environment.interfaces import Dispatch, Wait
from environment.public import PublicSchedulingState


def action_batch(frames):
    lengths = np.fromiter((len(f) for f in frames), dtype=np.int64, count=len(frames))
    if not len(frames) or lengths.min() < 1:
        raise ValueError('The actor needs at least one legal decision per state')
    features = np.zeros((len(frames), int(lengths.max()), FEATURE_DIM), dtype=np.float32)
    for i, f in enumerate(frames):
        features[i, :len(f)] = f
    return torch.from_numpy(features), torch.from_numpy(np.arange(features.shape[1]) < lengths[:, None])


class DispatchActorCritic(nn.Module):
    """Permutation-equivariant actor over competing actions and a permutation-invariant critic."""
    def __init__(self, spec):
        super().__init__()
        self.spec = dict(spec)
        d = spec['width']
        self.embed = nn.Sequential(nn.Linear(FEATURE_DIM,d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d,d), nn.SiLU())
        self.query, self.key, self.value = (nn.Linear(d,d,bias=False) for _ in range(3))
        self.fuse = nn.Sequential(nn.Linear(3*d,d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d,d), nn.SiLU())
        self.readout = nn.Linear(d,1)
        self.skip = nn.Linear(FEATURE_DIM,1,bias=False)
        self.critic = nn.Sequential(nn.Linear(2*d,d), nn.SiLU(), nn.Linear(d,1))
        with torch.no_grad():
            self.readout.weight.mul_(.1)
            self.skip.weight.zero_()
            self.skip.weight[0,PRIOR_INDEX] = spec['prior_init']

    def forward(self, x, mask):
        x = torch.clamp(x,-12,12)
        h = self.embed(x)
        mean = (h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        key = self.key(h)
        affinity = self.query(h) @ key.transpose(1,2) / math.sqrt(key.shape[-1])
        attended = torch.softmax(affinity.masked_fill(~mask[:,None,:],-1e9),2) @ self.value(h)
        choices = self.fuse(torch.cat([h,attended,h-mean[:,None,:]],2))
        logits = self.readout(choices).squeeze(-1) + self.skip(x).squeeze(-1)
        peak = h.masked_fill(~mask.unsqueeze(-1),-1e9).amax(1)
        return logits.masked_fill(~mask,-1e9), self.critic(torch.cat([mean,peak],1)).squeeze(1)

    @torch.no_grad()
    def act_public(self, state):
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:
            raise ValueError('A public decision with legal actions is required')
        k=0
        if len(state.raw_actions)>1:
            x,mask = action_batch([encode_public(state,self.spec['feature_level'])])
            logits,_ = self(x,mask)
            k=int(logits[0].argmax())
        task,machine,order=state.raw_actions[k]
        return Wait() if task<0 else Dispatch(int(state.original_ids[order]),int(machine))


def behavior(logits, mask, temperature, epsilon):
    prob = (1-epsilon)*torch.softmax(logits/temperature,1) + epsilon*mask/mask.sum(1,keepdim=True)
    return prob, prob.clamp_min(1e-12).log()
