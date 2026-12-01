"""An action-set actor and distributional value head trained on real scheduling continuations."""
import numpy as np
import torch
from torch import nn

from agent.belief_beam import beam_outcomes
from agent.recourse_features import encode_public
from environment.interfaces import Dispatch, Wait
from environment.public import PublicSchedulingState


WIDTH = 37
OUTCOME_COLUMNS = (0, 1, 4, 5, 6, 7, 8, 9, 17)


def decision_features(state):
    if not isinstance(state, PublicSchedulingState) or not state.raw_actions:
        raise ValueError("An arrived-order snapshot with legal actions is required")
    physical = encode_public(state, 1)[:, :28]
    outcomes = beam_outcomes(state, width=4, depth=2)
    relative = outcomes[:, OUTCOME_COLUMNS].copy()
    relative -= relative.mean(0)
    return np.column_stack((physical, relative)).astype(np.float32), int(outcomes[:, 10].sum())


def pack(frames):
    if not frames or any(f.ndim != 2 or f.shape[1] != WIDTH or not len(f) for f in frames):
        raise ValueError("Every observation needs a nonempty matrix of public dispatch features")
    lengths = np.asarray([len(f) for f in frames])
    x = np.zeros((len(frames), lengths.max(), WIDTH), np.float32)
    for i, f in enumerate(frames):
        x[i, :len(f)] = f
    return torch.from_numpy(x), torch.from_numpy(np.arange(x.shape[1]) < lengths[:, None])


class ExperienceGraphActor(nn.Module):
    """Estimate action preferences and a distribution of relative achievable order counts."""
    def __init__(self, spec):
        super().__init__()
        self.spec = dict(spec)
        d = spec["width"]
        self.encoder = nn.Sequential(nn.Linear(WIDTH,d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d,d))
        self.attention = nn.MultiheadAttention(d, 4, batch_first=True)
        self.transition = nn.Sequential(nn.Linear(3*d,d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d,d), nn.GELU())
        self.preferences = nn.Linear(d, 1)
        self.advantage = nn.Linear(d, 5)
        self.value = nn.Sequential(nn.Linear(2*d,d), nn.GELU(), nn.Linear(d,1))
        self.register_buffer("atoms", torch.arange(-2.,3.))
        nn.init.zeros_(self.preferences.weight)
        nn.init.zeros_(self.preferences.bias)
        nn.init.zeros_(self.advantage.weight)
        nn.init.zeros_(self.advantage.bias)
        self.view = "deep"

    def outputs(self, x, mask):
        h = self.encoder(x.clamp(-10.,10.))
        attention, _ = self.attention(h,h,h,key_padding_mask=~mask,need_weights=False)
        mean = (h * mask[:,:,None]).sum(1) / mask.sum(1,keepdim=True)
        representation = self.transition(torch.cat((h,attention,h-mean[:,None]),dim=-1))
        atoms = self.advantage(representation)
        expected = (atoms.softmax(-1) * self.atoms).sum(-1)
        learned = self.preferences(representation).squeeze(-1) + expected
        prior = self.spec["prior_scale"] * x[:,:,28]
        logits = learned + prior
        if self.view == "neural_only":
            logits = learned
        elif self.view == "prior_only":
            logits = prior
        elif self.view == "no_atoms":
            logits = self.preferences(representation).squeeze(-1) + prior
        peak = h.masked_fill(~mask[:,:,None], -1e9).amax(1)
        v = self.value(torch.cat((mean,peak),dim=1)).squeeze(1)
        return logits.masked_fill(~mask,-1e9), v, atoms

    def forward(self, x, mask):
        logits, v, _ = self.outputs(x,mask)
        return logits, v

    @torch.no_grad()
    def act_public(self, state):
        if not isinstance(state, PublicSchedulingState) or not state.raw_actions:
            raise ValueError("An arrived-order snapshot with legal actions is required")
        a = 0
        if len(state.raw_actions) > 1:
            frame, _ = decision_features(state)
            a = int(self(*pack([frame]))[0].argmax())
        t,m,j = state.raw_actions[a]
        return Wait() if t < 0 else Dispatch(int(state.original_ids[j]), int(m))
