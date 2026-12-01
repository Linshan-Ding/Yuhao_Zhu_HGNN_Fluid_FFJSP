"""Learn risk and the size of an action correction from the competing feasible commitments."""
import torch
from torch import nn

from agent.dispatch_actor_critic import action_batch
from agent.recourse_actor_critic import RecourseActorCritic
from agent.recourse_features import PRIOR_INDEX
from environment.interfaces import Dispatch, Wait
from environment.public import PublicSchedulingState


class FrontierActorCritic(RecourseActorCritic):
    """Distributional actor with a state-dependent trust region around the frontier estimate."""

    def __init__(self, spec):
        super().__init__(spec)
        self.skip = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.skip.weight, spec['prior_init'])
        self.gate = nn.Sequential(nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def outputs(self, x, mask):
        x = x.clamp(-12, 12)
        h = self.embed(x)
        mean = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        attention = self.query(h) @ self.key(h).transpose(1, 2) / h.shape[-1] ** .5
        pooled = attention.masked_fill(~mask[:, None, :], -1e9).softmax(2) @ self.value(h)
        choice = self.fuse(torch.cat((h, pooled, h - mean[:, None]), 2))
        peak = h.masked_fill(~mask.unsqueeze(-1), -1e9).amax(1)
        value = self.critic(torch.cat((mean, peak), 1)).squeeze(1)
        raw = self.distribution(choice)
        gaps = torch.cat((torch.zeros_like(raw[:, :, :1]), torch.nn.functional.softplus(raw[:, :, 1:]).cumsum(2) * .25), 2)
        q = raw[:, :, :1] + gaps
        center = (q[:, :, 2] * mask).sum(1) / mask.sum(1)
        q = q + (value - center)[:, None, None]
        lower = .7 * q[:, :, 2] + .3 * q[:, :, 0]
        lower = lower - (lower * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)
        gain = self.readout(choice).squeeze(-1) + self.spec['q_gain'] * lower
        gain = gain - (gain * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)
        radius = self.spec['correction_radius'] * (0.5 + self.gate(x[:, :, 29:37]).squeeze(-1).sigmoid())
        reference = self.skip(x[:, :, PRIOR_INDEX:PRIOR_INDEX + 1]).squeeze(-1)
        logits = reference + radius * (gain / radius).tanh()
        return logits.masked_fill(~mask, -1e9), value, q

    @torch.no_grad()
    def act_public(self, state):
        from agent.event_frontier import encode_frontier
        if not isinstance(state, PublicSchedulingState) or not state.raw_actions:
            raise ValueError('Expected a public scheduling decision')
        index = 0
        if len(state.raw_actions) > 1:
            x, mask = action_batch([encode_frontier(state)])
            index = int(self(x, mask)[0][0].argmax())
        task, machine, order = state.raw_actions[index]
        return Wait() if task < 0 else Dispatch(int(state.original_ids[order]), int(machine))
