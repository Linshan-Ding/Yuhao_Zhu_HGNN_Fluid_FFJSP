"""Equal-budget posterior planner with the learned action head held at its neutral output."""

import numpy as np

from agent.paired_dispatch import evidence_frame
from environment.interfaces import Dispatch, Wait
from environment.public import PublicSchedulingState


class FixedPosteriorHead:
    def __init__(self, main_spec):
        if main_spec["policy"] != "paired_dispatch":
            raise ValueError(
                "The fixed head requires the full paired-posterior evidence"
            )
        self.spec = dict(main_spec)

    def scores(self, frame):
        mean, lower = frame[:, 34], frame[:, 35]
        # Both sigmoid gates equal sigmoid(0) = 0.5. The relative neural preference is zero.
        gain = mean - (0.15 + 0.55 * 0.5) * (mean - lower)
        return (
            self.spec["gain_scale"] * gain
            + self.spec["anchor_bonus"] * frame[:, 36]
            + self.spec["prior_weight"] * np.clip(frame[:, 33], -2, 0)
        )

    def act_public(self, state):
        if not isinstance(state, PublicSchedulingState) or not state.raw_actions:
            raise ValueError("An arrived-only state with legal commitments is required")
        index = 0
        if len(state.raw_actions) > 1:
            frame, _ = evidence_frame(state, self.spec)
            index = int(np.argmax(self.scores(frame)))
        kind, machine, order = state.raw_actions[index]
        return (
            Wait()
            if kind < 0
            else Dispatch(int(state.original_ids[order]), int(machine))
        )
