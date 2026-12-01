"""Public demand history appended to each observable dispatch and its recourse certificates."""

import numpy as np
import torch

from agent._causal_six_population import belief
from agent.tree_dispatch import TOTAL, encode_tree
from environment.public import PublicSchedulingState

WIDTH = TOTAL + 8


def attach_history(state, physical):
    if not isinstance(state, PublicSchedulingState):
        raise TypeError("A policy may only inspect released orders")
    seen = state.instance.arrival_times
    model = belief(state)
    mean = np.dot(model.rate, model.probability)
    sd = np.sqrt(np.dot((model.rate - mean) ** 2, model.probability))
    scale = max(float(state.t_ref), 1.0)
    history = np.asarray(
        [
            np.log1p(len(seen)),
            np.log1p((state.now - seen.min()) / scale),
            np.log1p((state.now - seen.max()) / scale),
            model.stop,
            mean,
            sd / max(mean, 1e-7),
            model.allowance_scale,
            np.dot(np.arange(len(model.caps)), model.caps) / 6.0,
        ],
        dtype=np.float32,
    )
    if not np.isfinite(history).all():
        raise FloatingPointError("The public demand history contains a nonfinite value")
    return np.column_stack((physical, np.broadcast_to(history, (len(physical), len(history)))))


def policy_frame(state, spec):
    return attach_history(state, encode_tree(state, spec)[0])


def pack(frames):
    if not frames or any(f.ndim != 2 or not len(f) or f.shape[1] != WIDTH for f in frames):
        raise ValueError("A batch needs nonempty legal menus with the public demand history attached")
    sizes = np.asarray([len(f) for f in frames])
    x = np.zeros((len(frames), sizes.max(), WIDTH), np.float32)
    for i, f in enumerate(frames):
        x[i, : len(f)] = f
    return torch.from_numpy(x), torch.from_numpy(np.arange(x.shape[1])[None, :] < sizes[:, None])
