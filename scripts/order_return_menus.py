"""A per-training-shop cache of the public action encoder used by the deployed actor."""

from tree_policy_learning import PublicMenus

from agent.return_advantage_features import attach_history
from agent.tree_dispatch import TOTAL


class HistoryMenus(PublicMenus):
    def get(self, state):
        key, frame = super().get(state)
        if frame.shape[1] == TOTAL:
            frame = attach_history(state, frame)
            self.frames[key] = frame
        return key, frame
