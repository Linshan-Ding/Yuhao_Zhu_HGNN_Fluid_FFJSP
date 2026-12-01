"""Trainable action scoring inside paired, causal event-model continuations."""
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from agent.event_frontier import _price_for
from agent.recourse_features import public_catalog
from agent.recourse_scenarios import EXPERTS, _Inputs, _Scenarios, _context, paired_futures
from environment.public import PublicSchedulingState


LOCAL_NAMES = (
    "is_wait", "stage_progress", "committed_or_held_time", "fast_route_remaining",
    "due_window", "post_route_slack", "avoidable_first_stage_delay", "priced_busy_or_held_time",
    "priced_downstream_route", "log_ready_rivals", "total_rival_stage_delay",
    "next_known_machine_release", "faster_busy_machine_gain", "ready_jobs_per_idle_machine",
)
LOCAL_DIM, HIDDEN_DIM = len(LOCAL_NAMES), 12
PACKED_DIM = HIDDEN_DIM * LOCAL_DIM + HIDDEN_DIM + HIDDEN_DIM + 1
POLICY_NAMES = (*EXPERTS, "neural")
RAW_NAMES = ("on_time", "value", "wasted_work", "priced_work", "future_on_time", "clearance",
             "suffix_decisions", "suffix_waits", "neural_scoring_decisions", "neural_candidate_scores")
VALUE_NAMES = (
    "neural_mean_value", "centered_neural_mean_value", "neural_mean_on_time", "neural_mean_known_on_time",
    "neural_known_only_on_time", "strongest_rule_mean_value", "paired_mean_value_gain", "paired_mean_count_gain",
    "neural_lower_tail_value", "paired_lower_tail_value_gain", "paired_value_gain_variance", "neural_mean_priced_work",
)
_EMPTY = _Scenarios(np.zeros(1, np.int32), np.zeros((1, 1), np.int32), np.zeros((1, 1)), np.zeros((1, 1)))


class ContinuationMLP(nn.Module):
    """A shared pointwise policy for real actions and all simulated suffix actions."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(LOCAL_DIM, HIDDEN_DIM)
        self.readout = nn.Linear(HIDDEN_DIM, 1)

    def forward(self, rows):
        return self.readout(torch.tanh(self.hidden(rows))).squeeze(-1)


def pack_parameters(model_or_state_dict, prefix=""):
    """Snapshot the scorer parameters for native deployment, retaining no autograd graph.

    Pass a ContinuationMLP, its state_dict, or a larger state_dict with its dotted
    prefix, such as prefix="continuation.".
    """
    values = model_or_state_dict.state_dict() if isinstance(model_or_state_dict, nn.Module) else model_or_state_dict
    if not isinstance(values, Mapping):
        raise TypeError("pack_parameters expects a torch module or state_dict")
    fields = (("hidden.weight", (HIDDEN_DIM, LOCAL_DIM)), ("hidden.bias", (HIDDEN_DIM,)),
              ("readout.weight", (1, HIDDEN_DIM)), ("readout.bias", (1,)))
    arrays = []
    for name, shape in fields:
        value = values[prefix + name]
        if tuple(value.shape) != shape:
            raise ValueError(f"invalid continuation parameter {name}: expected {shape}")
        if isinstance(value, torch.Tensor):
            value = value.detach().to(device="cpu", dtype=torch.float32).numpy()
        arrays.append(np.asarray(value, dtype=np.float32).reshape(-1))
    return _packed(np.concatenate(arrays))


def _packed(parameters):
    if isinstance(parameters, (nn.Module, Mapping)):
        return pack_parameters(parameters)
    packed = np.ascontiguousarray(parameters, dtype=np.float32)
    if packed.shape != (PACKED_DIM,) or not np.all(np.isfinite(packed)):
        raise ValueError(f"continuation parameters must contain {PACKED_DIM} finite float32 values")
    return packed


@lru_cache(maxsize=1)
def _library():
    source = Path(__file__).with_name("neural_continuation_kernel.cpp")
    base = source.with_name("recourse_kernel.cpp")
    fingerprint = hashlib.sha256(source.read_bytes() + base.read_bytes()).hexdigest()[:20]
    windows = sys.platform == "win32"
    target = source.parents[1] / "result" / "drl_epoch_pilot" / "build" / (
        f"neural_continuation_{fingerprint}_{ctypes.sizeof(ctypes.c_void_p) * 8}" + (".dll" if windows else ".so")
    )
    if not target.is_file():
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            raise RuntimeError("A C++17 g++ or clang++ compiler is needed to build the neural rollout kernel")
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
    lib = ctypes.CDLL(str(target))
    lib.continuation_local.argtypes = [ctypes.POINTER(_Inputs), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.continuation_local.restype = None
    lib.continuation_evaluate.argtypes = [ctypes.POINTER(_Inputs), ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
                                           ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                           ctypes.c_void_p, ctypes.c_int]
    lib.continuation_evaluate.restype = ctypes.c_int
    return lib


def _prepare(state, catalog, draws):
    params, arrays, _ = _context(state, catalog, draws)
    prices = _price_for(state, catalog)
    params.price = prices.machine.ctypes.data
    params.cost_tail = prices.tail.ctypes.data
    rate = (len(state.status) + 3.0) / (state.now - state.instance.arrival_times.min() + 4.0 * prices.takt)
    rho = rate * prices.takt
    params.pressure = 0.8 * rho / (1.0 + rho)
    return params, (arrays, prices)


def _check_state(state):
    if not isinstance(state, PublicSchedulingState):
        raise TypeError("a PublicSchedulingState is required")


def _local(state, parameters=None):
    _check_state(state)
    rows = np.empty((len(state.raw_actions), LOCAL_DIM), dtype=np.float32)
    scores = None if parameters is None else np.empty(len(rows), dtype=np.float32)
    if len(rows):
        params, keep_alive = _prepare(state, public_catalog(state), _EMPTY)
        packed = None if parameters is None else _packed(parameters)
        _library().continuation_local(ctypes.byref(params), None if packed is None else packed.ctypes.data,
                                      rows.ctypes.data, None if scores is None else scores.ctypes.data)
    return rows, scores


def local_features(state: PublicSchedulingState) -> np.ndarray:
    """Float32 [legal action, 14], in raw action order, using the live policy's feature code.

    Times are divided by the public reference route time. Work is priced by the
    nominal catalog routing dual. Rival delay measures the extra earliest
    current-stage completion time summed over revealed rivals. All inputs are
    clipped to [-8,8]. A wait uses only its next visible machine release.
    """
    return _local(state)[0]


def torch_logits(model, state):
    """Differentiable live-action logits on the scorer's current device and dtype."""
    param = next(model.parameters())
    return model(torch.as_tensor(local_features(state), device=param.device, dtype=param.dtype))


def native_logits(state, parameters):
    """The deployed native scorer on the same real action rows, for verification."""
    return _local(state, parameters)[1]


def continuation_outcomes(state, parameters, *, draws=None, audit=None):
    """Return raw [draw, root action, continuation policy, metric], trace and counts.

    POLICY_NAMES and RAW_NAMES label the last two axes. The optional audit key is
    (draw, root action, continuation policy). Trace times are relative to the
    root and job indices run through active public orders, then synthetic orders.
    The neural continuation greedily scores every non-singleton legal suffix
    decision using the supplied parameters. It sees each simulated arrival only
    after it appears. The forced first move is shared across all four policies.
    """
    _check_state(state)
    if not state.raw_actions:
        raise ValueError("continuation evaluation needs a decision state")
    catalog = public_catalog(state)
    if draws is None:
        draws = paired_futures(state, catalog)
    if draws.count[0] != 0:
        raise ValueError("the first draw must be the known-only baseline")
    packed = _packed(parameters)
    params, keep_alive = _prepare(state, catalog, draws)
    result = np.empty((params.draws, params.actions, len(POLICY_NAMES), len(RAW_NAMES)))
    ntrace = 0 if audit is None else 2 * (params.known + params.future_limit) * params.stages + params.machines + 8
    trace = np.empty((ntrace, 3))
    key = (-1, -1, -1) if audit is None else audit
    if audit is not None and any(not (0 <= i < n) for i, n in zip(key, result.shape[:3], strict=True)):
        raise ValueError("invalid continuation audit key")
    cfg = state.cfg["action_space"]
    length = _library().continuation_evaluate(
        ctypes.byref(params), packed.ctypes.data, int(cfg["exposure"] == "hopeful_first"),
        float(cfg["exposure_threshold"]), result.ctypes.data, *key, trace.ctypes.data, len(trace))
    if length < 0:
        raise RuntimeError("neural rollout trace capacity exceeded")
    rollouts = int(np.prod(result.shape[:3]))
    suffix = int(result[..., 6].sum())
    counts = dict(rollouts=rollouts, paired_draws=params.draws, forced_first_steps=rollouts,
                  suffix_steps=suffix, branch_steps=rollouts + suffix,
                  neural_suffix_steps=int(result[:, :, -1, 6].sum()),
                  rule_suffix_steps=int(result[:, :, :-1, 6].sum()),
                  neural_scoring_decisions=int(result[..., 8].sum()), neural_candidate_scores=int(result[..., 9].sum()))
    return result, trace[:length], counts


def summarize_values(raw):
    """Summarize paired raw outcomes. Strongest rule is fixed per first move across draws."""
    rules = raw[:, :, :-1]
    neural = raw[:, :, -1]
    strongest = rules[:, :, :, 1].mean(axis=0).argmax(axis=1)
    control = rules[:, np.arange(len(strongest)), strongest]
    value = neural[:, :, 1]
    mean = value.mean(axis=0)
    gain = value - control[:, :, 1]
    result = np.column_stack((
        mean, mean - mean.mean(), neural[:, :, 0].mean(axis=0),
        (neural[:, :, 0] - neural[:, :, 4]).mean(axis=0), neural[0, :, 0],
        control[:, :, 1].mean(axis=0), gain.mean(axis=0),
        (neural[:, :, 0] - control[:, :, 0]).mean(axis=0), np.sort(value, axis=0)[:2].mean(axis=0),
        np.sort(gain, axis=0)[:2].mean(axis=0), gain.var(axis=0), neural[:, :, 3].mean(axis=0),
    ))
    return np.ascontiguousarray(result, dtype=np.float32)


def continuation_values(state, parameters, *, draws=None):
    """Float32 [legal action, 12]. Columns 0 and 1 contain only neural continuation returns."""
    _check_state(state)
    if not state.raw_actions:
        return np.empty((0, len(VALUE_NAMES)), dtype=np.float32)
    raw, _, _ = continuation_outcomes(state, parameters, draws=draws)
    return summarize_values(raw)
