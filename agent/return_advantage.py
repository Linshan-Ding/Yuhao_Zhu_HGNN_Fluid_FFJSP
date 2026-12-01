"""Attention policy with separate observed-order and future-order return advantages."""

import math

import torch
from torch import nn

from agent.query_dispatch import ADVISER
from agent.return_advantage_features import WIDTH, pack, policy_frame
from agent.tree_dispatch import ERROR, LOW, MASK, MEAN
from environment.interfaces import Dispatch, Wait
from environment.public import PublicSchedulingState


def reference_indices(x, mask):
    """Use the identical action ordering and tie resolution as the 16-world reference."""
    certified = (x[:, :, MASK] > 0.5) & mask & (x[:, :, LOW] >= 0.25)
    lower = x[:, :, MEAN] - x[:, :, ERROR]
    certified = certified & (lower >= 0.25)
    largest = lower.masked_fill(~certified, -torch.inf).amax(1, keepdim=True)
    tied = certified & (lower == largest)
    robust = x[:, :, 106].masked_fill(~tied, -torch.inf).argmax(1)
    return torch.where(certified.any(1), robust, x[:, :, ADVISER].masked_fill(~mask, -torch.inf).argmax(1))


class DispatchAdvantageActor(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.view = "deep"
        d, k = spec["width"], spec["projection_width"]
        if d % 4 or k % 2:
            raise ValueError(
                "Four attention heads and paired trigonometric features require compatible widths"
            )
        self.encode = nn.Sequential(nn.Linear(WIDTH, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.attend = nn.MultiheadAttention(d, 4, batch_first=True)
        self.compare = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d), nn.LayerNorm(d))
        self.actor = nn.Linear(d, 1, bias=False)
        self.order_gain = nn.Linear(d, 2)
        self.value = nn.Sequential(nn.Linear(3 * d, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, 1))
        self.projection = nn.Linear(k, 1, bias=False)
        self.projection.requires_grad_(False)
        self.register_buffer("frequencies", torch.randn(WIDTH, k // 2) * spec["projection_frequency"])
        self.register_buffer("phase", torch.rand(k // 2) * (2 * math.pi))
        with torch.no_grad():
            self.actor.weight.zero_()
            self.order_gain.weight.zero_()
            self.order_gain.bias.zero_()
            self.projection.weight.zero_()

    def outputs(self, x, mask):
        reference = reference_indices(x, mask)
        rows = torch.arange(len(x), device=x.device)
        ref = reference[:, None]
        tokens = x.clamp(-7.0, 7.0)
        encoded = self.encode(tokens)
        environment = (encoded * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        anchor = encoded[rows, reference]
        attention, _ = self.attend(encoded, encoded, encoded, key_padding_mask=~mask, need_weights=False)
        pairs = self.compare(
            torch.cat((encoded, attention, encoded - anchor[:, None], encoded - environment[:, None]), dim=2)
        )
        # The conditional gain of the reference against itself is identically zero in both cohorts.
        raw_gain = 3 * torch.tanh(self.order_gain(pairs) / 3.0)
        gains = raw_gain - raw_gain[rows, reference][:, None, :]
        policy = self.spec["ppo_radius"] * self.actor(pairs).squeeze(2).tanh()
        directions = tokens.tanh() @ self.frequencies + self.phase
        phi = torch.cat((directions.cos(), directions.sin()), dim=2) / math.sqrt(self.frequencies.shape[1])
        fixed = self.projection(phi).squeeze(2)
        old = x[:, :, 107].masked_fill(~mask, -torch.inf)
        base = 2.0 * (old - old.amax(1, keepdim=True)).clamp(-4, 0)
        base = base.scatter(1, ref, self.spec["choice_margin"])
        learned = self.spec["advantage_scale"] * gains.sum(2)
        if self.view == "cohort_only":
            scores = base + learned
        elif self.view == "neural_only":
            scores = learned + policy + fixed
        elif self.view == "actor_only":
            scores = base + policy + fixed
        elif self.view == "prior_only":
            scores = base
        elif self.view in ("initial", "deep"):
            scores = base + learned + policy + fixed
        else:
            raise ValueError(f"Unrecognized return policy view {self.view!r}")
        pooled = encoded.masked_fill(~mask[:, :, None], -torch.inf).amax(1)
        critic = self.value(torch.cat((environment, anchor, pooled), 1)).squeeze(1)
        return scores.masked_fill(~mask, -1e9), critic, phi, base.masked_fill(~mask, -1e9), gains

    def components(self, x, mask):
        return self.outputs(x, mask)[:4]

    def forward(self, x, mask):
        return self.outputs(x, mask)[:2]

    @torch.no_grad()
    def act_public(self, state):
        if not isinstance(state, PublicSchedulingState) or not state.raw_actions:
            raise ValueError("Dispatch requires the arrived orders and a nonempty legal menu")
        chosen = 0
        if len(state.raw_actions) > 1:
            chosen = int(self(*pack([policy_frame(state, self.spec)]))[0][0].argmax())
        task, machine, order = state.raw_actions[chosen]
        return Wait() if task < 0 else Dispatch(int(state.original_ids[order]), int(machine))
