"""Causal dispatch-and-controller choices inside shared short-horizon futures."""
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

from agent.neural_continuation import HIDDEN_DIM, LOCAL_DIM, RAW_NAMES, _check_state, _packed, _prepare
from agent.recourse_features import public_catalog
from agent.recourse_scenarios import EXPERTS, _Inputs, paired_futures


WIDTH, DEPTH = 6, 2
OPTION_POLICIES = (*EXPERTS, "scorer", "executed_option")
OPTION_NAMES = (
    "option_mean_value", "centered_option_mean_value", "option_mean_on_time", "option_known_only_on_time",
    "option_mean_known_on_time", "strongest_rule_mean_value", "direct_scorer_mean_value",
    "paired_gain_over_rule", "paired_gain_over_scorer", "paired_count_gain_over_rule", "lower_tail_option_value",
    "lower_tail_gain_over_rule", "gain_variance_over_rule", "nonnegative_gain_share",
    "known_only_search_value_gain", "option_mean_priced_work",
)
VALUE_NAMES = OPTION_NAMES
WORK_NAMES = ("unique_public_prefixes", "prefix_cache_hits", "distinct_inner_actions", "inner_rollouts",
              "inner_steps", "inner_scorer_decisions", "inner_candidate_scores", "executed_searches",
              "changed_next_actions", "changed_controllers", "proposal_scorer_decisions", "proposal_candidate_scores")


@lru_cache(maxsize=1)
def fixed_option_parameters():
    """A training-free physical dispatch rule on the identical 14×12×1 scorer path.

    The fourth expert rewards viable routes and penalizes avoidable processing,
    bottleneck occupation and the delay imposed on currently visible rivals.
    All four experts, including this fixed controller, remain in the ablation.
    """
    first = np.zeros((HIDDEN_DIM, LOCAL_DIM), dtype=np.float32)
    bias = np.zeros(HIDDEN_DIM, dtype=np.float32)
    last = np.zeros(HIDDEN_DIM, dtype=np.float32)
    terms = (
        (5, 3., .65, 1.8), (7, 1.5, 0., -.85), (8, 1., 0., -.50),
        (10, 2., 0., -.85), (6, 3., 0., -.55), (2, 1., 0., -.30),
        (1, 1., 0., .18), (12, 2., 0., .32), (0, 1., 0., -.18),
    )
    for h, (column, coefficient, offset, output) in enumerate(terms):
        first[h, column], bias[h], last[h] = coefficient, offset, output
    vector = np.concatenate((first.ravel(), bias, last, np.zeros(1, np.float32)))
    vector.flags.writeable = False
    return vector


@lru_cache(maxsize=1)
def _kernel():
    source = Path(__file__).with_name("option_search_kernel.cpp")
    neural = source.with_name("neural_continuation_kernel.cpp")
    events = source.with_name("recourse_kernel.cpp")
    fingerprint = hashlib.sha256(source.read_bytes() + neural.read_bytes() + events.read_bytes()).hexdigest()[:20]
    windows = sys.platform == "win32"
    target = source.parents[1] / "result" / "drl_epoch_pilot" / "build" / (
        f"option_{fingerprint}_{ctypes.sizeof(ctypes.c_void_p) * 8}" + (".dll" if windows else ".so")
    )
    if not target.is_file():
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            raise RuntimeError("A C++17 g++ or clang++ compiler is needed to build the option search")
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
    run = ctypes.CDLL(str(target)).option_evaluate
    run.argtypes = [ctypes.POINTER(_Inputs), ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_int,
                    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    run.restype = ctypes.c_int
    return run


def _validate_draws(state, draws):
    count = np.asarray(draws.count)
    shape = draws.product.shape
    if (count.ndim != 1 or not len(count) or count[0] != 0 or not np.issubdtype(count.dtype, np.integer)
            or len(shape) != 2 or shape[0] != len(count) or draws.arrival.shape != shape or draws.due.shape != shape
            or np.any(count < 0) or np.any(count > shape[1])):
        raise ValueError("paired scenario dimensions or counts are invalid")
    used = np.arange(shape[1]) < count[:, None]
    product, arrival, due = draws.product[used], draws.arrival[used], draws.due[used]
    if (not np.issubdtype(product.dtype, np.integer) or np.any(product < 0)
            or np.any(product >= state.instance.product_count) or not np.isfinite(arrival).all()
            or not np.isfinite(due).all() or np.any(arrival <= 1e-9)):
        raise ValueError("paired scenarios require valid products, future arrivals and finite deadlines")


def option_outcomes(state, packed=None, *, draws=None, width=WIDTH, depth=DEPTH, audit=None):
    """Return [draw, first action, policy, RAW_NAMES], an optional trace, and branch accounting.

    Policy slots 0–3 use a single causal expert. Slot 4 starts with the best
    expert on the known-only continuation of the fixed first move. At each
    permitted conflict it executes a legal (action, controller) pair selected
    on revealed work and then follows that controller. No draw-specific future
    information is available to either the inner search or the active controller.

    None uses the fixed fourth expert on the same native MLP and search path.
    The decision budget is identical. Realized step counts can differ when a
    different decision changes the future set of conflicts.
    """
    _check_state(state)
    if not state.raw_actions:
        raise ValueError("option search needs a decision state")
    if not isinstance(width, int) or width < 5 or not isinstance(depth, int) or not 0 <= depth <= 2:
        raise ValueError("width must cover four proposals and a wait, and depth must be 0, 1 or 2")
    if audit is not None and len(audit) != 3:
        raise ValueError("audit must identify a draw, first action, and policy")
    catalog = public_catalog(state)
    if draws is None:
        draws = paired_futures(state, catalog)
    _validate_draws(state, draws)
    params, keep_alive = _prepare(state, catalog, draws)
    scorer = fixed_option_parameters() if packed is None else _packed(packed)
    raw = np.empty((params.draws, params.actions, len(OPTION_POLICIES), len(RAW_NAMES)))
    totals = np.zeros(len(WORK_NAMES), dtype=np.int64)
    key = (-1, -1, -1) if audit is None else audit
    if audit is not None and any(not 0 <= i < n for i, n in zip(key, raw.shape[:3])):
        raise ValueError("invalid option search audit key")
    limit = 0 if audit is None else 2 * (params.known + params.future_limit) * params.stages + params.machines + 8
    trace = np.empty((limit, 3))
    cfg = state.cfg["action_space"]
    length = _kernel()(ctypes.byref(params), scorer.ctypes.data, int(cfg["exposure"] == "hopeful_first"),
                       float(cfg["exposure_threshold"]), width, depth, raw.ctypes.data, totals.ctypes.data,
                       *key, trace.ctypes.data, limit)
    if length < 0:
        raise RuntimeError("the option-search diagnostic trace exceeded its capacity")
    work = {name:int(n) for name, n in zip(WORK_NAMES, totals)}
    work["outer_rollouts"] = int(np.prod(raw.shape[:3]))
    work["outer_steps"] = work["outer_rollouts"] + int(raw[..., 6].sum())
    work["total_steps"] = work["outer_steps"] + work["inner_steps"]
    work["outer_candidate_scores"] = int(raw[..., 9].sum())
    work["total_candidate_scores"] = (work["inner_candidate_scores"] + work["proposal_candidate_scores"]
                                       + work["outer_candidate_scores"])
    return raw, trace[:length], work


def summarize_options(raw):
    option = raw[:, :, 4]
    direct = raw[:, :, 3]
    rules = raw[:, :, :3]
    fixed_rule = rules[:, :, :, 1].mean(axis=0).argmax(axis=1)
    ref = rules[:, np.arange(len(fixed_rule)), fixed_rule]
    value = option[:, :, 1]
    mean = value.mean(axis=0)
    gain = value - ref[:, :, 1]
    result = np.column_stack((
        mean, mean - mean.mean(), option[:, :, 0].mean(axis=0), option[0, :, 0],
        (option[:, :, 0] - option[:, :, 4]).mean(axis=0), ref[:, :, 1].mean(axis=0),
        direct[:, :, 1].mean(axis=0), gain.mean(axis=0), (value - direct[:, :, 1]).mean(axis=0),
        (option[:, :, 0] - ref[:, :, 0]).mean(axis=0), np.sort(value, axis=0)[:2].mean(axis=0),
        np.sort(gain, axis=0)[:2].mean(axis=0), gain.var(axis=0), (gain >= -1e-9).mean(axis=0),
        value[0] - raw[0, :, :4, 1].max(axis=1), option[:, :, 3].mean(axis=0),
    ))
    return np.ascontiguousarray(result, dtype=np.float32)


def option_values(state, packed=None, *, draws=None, width=WIDTH, depth=DEPTH):
    """One float32 row per legal move. Column 1 is centered executed option return."""
    _check_state(state)
    if not state.raw_actions:
        return np.empty((0, len(OPTION_NAMES)), dtype=np.float32)
    raw, _, _ = option_outcomes(state, packed, draws=draws, width=width, depth=depth)
    return summarize_options(raw)
