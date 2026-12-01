"""Bounded legal-event search over arrived orders for the learned dispatch policy."""
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache

import numpy as np

from agent.event_frontier import _price_for
from agent.recourse_features import FEATURE_DIM, PRIOR_INDEX, _local_features, feature_names, public_catalog
from agent.recourse_scenarios import _Inputs, _Scenarios, _context
from environment.env import IN_PROCESS, WAITING
from environment.public import PublicSchedulingState


WIDTH, DEPTH = 12, 4
_EMPTY = _Scenarios(np.zeros(1, dtype=np.int32), np.zeros((1, 1), dtype=np.int32),
                    np.zeros((1, 1)), np.zeros((1, 1)))
outcome_names = (
    "beam_prior", "shallow_prior", "best_return", "upper_return", "best_count", "upper_count",
    "shallow_count", "priced_work", "priced_clearance", "expert_spread", "expanded_children",
    "forced_starts", "bound_prunes", "merged_states", "width_drops", "competitive_depth",
    "expert_completions", "count_on_best_return_plan", "best_expert_return", "median_expert_return",
)
beam_feature_names = feature_names[:28] + (
    "centered_beam_prior", "centered_shallow_prior", "beam_improvement", "best_known_success_share",
    "known_count_gap", "return_bound_gap", "search_confidence", "expert_spread",
    "priced_work_per_order", "priced_clearance_per_order", "additional_known_completions",
    "success_share_on_best_return_plan",
)


@lru_cache(maxsize=1)
def _kernel():
    source = Path(__file__).with_name("belief_beam_kernel.cpp")
    dependency = source.with_name("recourse_kernel.cpp")
    fingerprint = hashlib.sha256(source.read_bytes() + dependency.read_bytes()).hexdigest()[:20]
    windows = sys.platform == "win32"
    target = source.parents[1] / "result" / "drl_epoch_pilot" / "build" / (
        f"beam_{fingerprint}_{ctypes.sizeof(ctypes.c_void_p) * 8}" + (".dll" if windows else ".so")
    )
    if not target.is_file():
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            raise RuntimeError("Building the legal-event beam kernel requires a C++17 g++ or clang++ compiler")
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(dir=target.parent, suffix=target.suffix)
        os.close(fd)
        try:
            flags = ["-static", "-s"] if windows else ["-fPIC"]
            subprocess.run([compiler, "-std=c++17", "-O3", "-shared", *flags, str(source), "-o", temp],
                           check=True, capture_output=True, text=True)
            if not target.is_file():
                try:
                    os.replace(temp, target)
                except PermissionError:
                    if not target.is_file():
                        raise
        finally:
            Path(temp).unlink(missing_ok=True)
    run = ctypes.CDLL(str(target)).beam_evaluate
    run.argtypes = [ctypes.POINTER(_Inputs), ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    run.restype = None
    return run


def beam_outcomes(state, catalog=None, width=WIDTH, depth=DEPTH):
    """Per-root feasible bounds, optimistic bounds and auditable search counts.

    Bounds apply to the no-new-arrivals continuation of the public snapshot.
    An unexpanded subtree contributes its optimistic bound at the width/depth
    cut. A value gap of zero certifies the shaped return for this finite problem.
    """
    if not isinstance(state, PublicSchedulingState):
        raise TypeError("beam_outcomes expects PublicSchedulingState")
    if width < 1 or depth < 1:
        raise ValueError("beam width and depth must be positive")
    if not state.raw_actions:
        return np.empty((0, len(outcome_names)), dtype=np.float64)
    if catalog is None:
        catalog = public_catalog(state)
    params, arrays, _ = _context(state, catalog, _EMPTY)
    prices = _price_for(state, catalog)
    params.price = prices.machine.ctypes.data
    params.cost_tail = prices.tail.ctypes.data
    rho = (len(state.status) + 3.0) * prices.takt / (state.now - state.instance.arrival_times.min() + 4 * prices.takt)
    params.pressure = 0.8 * rho / (1.0 + rho)
    out = np.empty((len(state.raw_actions), len(outcome_names)))
    _kernel()(ctypes.byref(params), width, depth, out.ctypes.data)
    return out


def encode_beam(state: PublicSchedulingState) -> np.ndarray:
    """Action-aligned learned-policy input. The search prior is centered in column 28."""
    if not isinstance(state, PublicSchedulingState):
        raise TypeError("encode_beam expects PublicSchedulingState")
    if not state.raw_actions:
        return np.empty((0, FEATURE_DIM), dtype=np.float32)
    catalog = public_catalog(state)
    features = _local_features(state, catalog)
    out = beam_outcomes(state, catalog)
    n = max(1, np.count_nonzero((state.status == WAITING) | (state.status == IN_PROCESS)))
    features[:, PRIOR_INDEX] = out[:, 0] - out[:, 0].mean()
    features[:, 29] = out[:, 1] - out[:, 1].mean()
    features[:, 30] = out[:, 0] - out[:, 1]
    features[:, 31] = out[:, 4] / n
    features[:, 32] = out[:, 5] - out[:, 4]
    features[:, 33] = out[:, 3] - out[:, 2]
    features[:, 34] = 1.0 / (1.0 + features[:, 33])
    features[:, 35] = out[:, 9]
    features[:, 36] = out[:, 7] / n
    features[:, 37] = out[:, 8] / n
    features[:, 38] = out[:, 4] - out[:, 6]
    features[:, 39] = out[:, 17] / n
    return features
