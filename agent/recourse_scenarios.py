"""Paired hypothetical arrivals and physically executable action continuations."""
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from agent.recourse_features import PRIOR_INDEX
from environment.env import IN_PROCESS, WAITING


DRAW_COUNT, FUTURE_LIMIT = 5, 2
EXPERTS = ("urgency", "work", "capacity")
_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class _Scenarios:
    count: np.ndarray
    product: np.ndarray
    arrival: np.ndarray  # All times are relative to the public decision epoch.
    due: np.ndarray


def paired_futures(state, catalog):
    """One empty continuation and four stratified renewal draws, common to all actions."""
    seen = state.instance.order_product
    arrivals = state.instance.arrival_times
    scale = max(float(state.t_ref), 1e-9)
    history = float(state.now - arrivals.min())
    gap = (history + 4.0 * catalog.takt) / (len(seen) + 3.0)
    mix = 1.0 + np.bincount(seen, minlength=state.instance.product_count)
    cdf = np.cumsum(mix) / mix.sum()
    ratios = np.sort((state.instance.due_dates - arrivals) / catalog.remaining[seen, 0])
    horizon = max(0.75 * scale, min(1.5 * scale, 3.0 * gap))
    count = np.zeros(DRAW_COUNT, dtype=np.int32)
    product = np.zeros((DRAW_COUNT, FUTURE_LIMIT), dtype=np.int32)
    arrival = np.zeros_like(product, dtype=np.float64)
    due = np.zeros_like(arrival)
    # Rotations use only observed prefix length and elapsed dimensionless time.
    # No instance identifier, episode seed, external RNG or unrevealed datum is used.
    phase = (0.61803398875 * len(seen) + 0.14142135624 * history / scale) % 1.0
    for s in range(1, DRAW_COUNT):
        clock = 0.0
        u = (s - 0.5) / (DRAW_COUNT - 1)
        for j in range(FUTURE_LIMIT):
            u_gap = (u + phase + j * 0.38196601125) % 1.0
            clock -= gap * np.log1p(-max(u_gap, 1e-7))
            if clock > horizon:
                break
            u_product = (3.0 * u + phase + 0.41421356237 * (j + 1)) % 1.0
            r = int(np.searchsorted(cdf, u_product, side="right"))
            u_due = (u + 0.73205080757 * (j + 1) + 0.5 * phase) % 1.0
            factor = ratios[min(int(u_due * len(ratios)), len(ratios) - 1)]
            product[s, j] = r
            arrival[s, j] = clock
            due[s, j] = clock + factor * catalog.remaining[r, 0]
            count[s] += 1
    return _Scenarios(count, product, arrival, due)


def _stage_dual(table):
    """Maximize mean least priced route at a stage over nonnegative unit-sum prices."""
    eligible = table > 0
    size = table.shape[1]
    if size == 1:
        return float(table.mean()), np.ones(1)
    if size == 2:
        # The dual is piecewise linear, bending when a flexible product changes
        # its cheapest machine. Its maximum occurs at a boundary or a bend.
        both = table[eligible.all(axis=1)]
        cuts = np.r_[0.0, both[:, 1] / both.sum(axis=1), 1.0]
        trials = np.column_stack((cuts, 1.0 - cuts))
    else:
        # On wider stages a bounded projected-supergradient iteration supplies
        # a feasible approximate dual. Catalogs are cached across all decisions.
        w = np.full(size, 1.0 / size)
        trials = [w]
        for t in range(24):
            assignment = np.argmin(np.where(eligible, table * w, np.inf), axis=1)
            slope = np.bincount(assignment, weights=table[np.arange(len(table)), assignment], minlength=size)
            v = w + slope / (max(np.linalg.norm(slope), 1e-9) * np.sqrt(t + 1.0))
            order = np.sort(v)[::-1]
            shift = (np.cumsum(order) - 1.0) / np.arange(1, size + 1)
            w = np.maximum(v - shift[np.flatnonzero(order > shift)[-1]], 0.0)
            trials.append(w)
        trials = np.asarray(trials)
    values = np.where(eligible[None], table[None] * trials[:, None], np.inf).min(axis=2).mean(axis=1)
    peak = float(values.max())
    return peak, trials[np.isclose(values, peak, rtol=1e-10, atol=1e-12)].mean(axis=0)


@lru_cache(maxsize=32)
def _prices(shape, sizes, blob):
    stages = len(sizes)
    table = np.frombuffer(blob, dtype=np.float64).reshape(-1, stages, shape[1])
    offsets = np.r_[0, np.cumsum(sizes)].astype(np.int32)
    bounds, weights = [], []
    for j in range(stages):
        bound, weight = _stage_dual(table[:, j, offsets[j]:offsets[j + 1]])
        bounds.append(bound)
        weights.append(weight)
    # Smooth between stages near the throughput bottleneck.
    shares = (np.asarray(bounds) / max(bounds)) ** 6
    shares /= shares.sum()
    machine = np.concatenate([share * weight / bound for share, weight, bound in zip(shares, weights, bounds)])
    fastest = np.where(table > 0, table, np.inf).min(axis=2)
    machine = 0.85 * machine + 0.15 / fastest.sum(axis=1).mean()
    costs = np.where(table > 0, table * machine, np.inf).min(axis=2)
    tail = np.zeros((len(table), stages + 1))
    tail[:, :-1] = np.cumsum(costs[:, ::-1], axis=1)[:, ::-1]
    return offsets, np.ascontiguousarray(machine), tail, float(max(bounds))


_INT_FIELDS = ("products", "stages", "machines", "known", "future_limit", "draws", "actions", "allow_wait")
_INT_ARRAYS = ("stage_offset", "known_product", "known_stage", "first_order", "first_machine",
               "future_count", "future_product")
_DBL_ARRAYS = ("proc", "remaining", "price", "cost_tail", "known_ready", "known_due", "base_free",
               "future_arrival", "future_due")


class _Inputs(ctypes.Structure):
    _fields_ = ([(name, ctypes.c_int) for name in _INT_FIELDS]
                + [("scale", ctypes.c_double), ("pressure", ctypes.c_double)]
                + [(name, ctypes.c_void_p) for name in _INT_ARRAYS + _DBL_ARRAYS])


@lru_cache(maxsize=1)
def _kernel():
    source = Path(__file__).with_name("recourse_kernel.cpp")
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    windows = sys.platform == "win32"
    target = _ROOT / "result" / "drl_epoch_pilot" / "build" / (
        f"recourse_{fingerprint}_{ctypes.sizeof(ctypes.c_void_p) * 8}" + (".dll" if windows else ".so")
    )
    if not target.is_file():
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            return None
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
    run = lib.recourse_evaluate
    run.argtypes = [ctypes.POINTER(_Inputs), ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    run.restype = ctypes.c_int
    return run


def scenario_backend():
    return "c++" if _kernel() is not None else "python"


def _context(state, catalog, draws):
    inst = state.instance
    offsets, price, tail, takt = _prices(catalog.durations.shape, tuple(inst.machines_per_stage),
                                        catalog.durations.tobytes())
    scale = max(float(state.t_ref), 1e-9)
    history = state.now - inst.arrival_times.min()
    rho = (len(inst.order_product) + 3.0) * takt / (history + 4.0 * takt)
    pressure = float(0.8 * rho / (1.0 + rho))
    active = np.flatnonzero((state.status == WAITING) | (state.status == IN_PROCESS))
    lookup = np.full(len(state.status), -1, dtype=np.int32)
    lookup[active] = np.arange(len(active))
    free = np.maximum(state.machine_free - state.now, 0.0)
    ready = np.zeros(len(active))
    busy = np.flatnonzero(state.machine_busy >= 0)
    ready[lookup[state.machine_busy[busy]]] = free[busy]
    raw = np.asarray(state.raw_actions, dtype=np.int32)
    orders = np.full(len(raw), -1, dtype=np.int32)
    dispatch = raw[:, 0] >= 0
    orders[dispatch] = lookup[raw[dispatch, 2]]
    dims = (inst.product_count, inst.stage_count, inst.machine_count, len(active), draws.product.shape[1],
            len(draws.count), len(raw), int(state.cfg["action_space"]["allow_noop"]))
    ints = (offsets, inst.order_product[active], state.stage[active] + (state.status[active] == IN_PROCESS),
            orders, raw[:, 1], draws.count, draws.product)
    doubles = (catalog.durations, catalog.remaining, price, tail, ready, inst.due_dates[active] - state.now,
               free, draws.arrival, draws.due)
    arrays = [np.ascontiguousarray(a, dtype=np.int32) for a in ints]
    arrays.extend(np.ascontiguousarray(a, dtype=np.float64) for a in doubles)
    return _Inputs(*dims, scale, pressure, *(a.ctypes.data for a in arrays)), arrays, active


def scenario_outcomes(state, catalog, draws=None, audit=None, reference=False):
    """Return [draw, action, expert, metric] and an optional compact decision trace.

    Each action sees the same draw. An expert can dispatch only work that has
    appeared by its simulated clock. Audit keys have order (draw, action, expert).
    """
    if draws is None:
        draws = paired_futures(state, catalog)
    params, arrays, active = _context(state, catalog, draws)
    kernel = None if reference else _kernel()
    if kernel is None:
        return _reference_outcomes(state, catalog, draws, params, active, audit)
    out = np.empty((params.draws, params.actions, len(EXPERTS), 6), dtype=np.float64)
    trace = np.empty((2 * (params.known + params.future_limit) * params.stages + params.machines + 8, 3))
    key = (-1, -1, -1) if audit is None else audit
    length = kernel(ctypes.byref(params), out.ctypes.data, *key, trace.ctypes.data, len(trace))
    if length < 0:
        raise RuntimeError("the compact rollout exceeded the diagnostic trace capacity")
    return out, trace[:length]


def _reference_outcomes(state, catalog, draws, params, active, audit):
    # The official simulator supplies a slow independent event clock and enforces
    # legality. Its public snapshot at each step hides the remaining synthetic arrivals.
    from agent.dispatch_redesign import _KnownRollout, _Prices, _catalog as order_catalog
    from environment.env import SchedulingEnv as EventEnv
    from environment.interfaces import Dispatch, Wait

    inst = state.instance
    blob = catalog.durations.tobytes()
    _, price, tail, takt = _prices(catalog.durations.shape, tuple(inst.machines_per_stage), blob)
    expert_catalog = order_catalog(catalog.durations.shape, inst.stage_count, blob)
    expert_prices = _Prices(price, tail, takt)
    output = np.empty((params.draws, params.actions, len(EXPERTS), 6))
    trace = []
    for s, new in enumerate(draws.count):
        targets = np.r_[active, np.arange(len(state.status), len(state.status) + new)]
        local = {int(o): k for k, o in enumerate(targets)}
        for a, (task, machine, order) in enumerate(state.raw_actions):
            for e, expert in enumerate(EXPERTS):
                branch = state.fork(draws.product[s, :new], state.now + draws.arrival[s, :new],
                                    state.now + draws.due[s, :new])
                action = Wait() if task < 0 else Dispatch(order, machine)
                paid = np.zeros(len(branch.status))
                prompt = 0.0
                for m, o in enumerate(state.machine_busy):
                    if (o >= 0 and state.stage[o] + 1 == inst.stage_count
                            and state.machine_free[m] <= inst.due_dates[o] + 1e-9):
                        prompt += params.scale / (params.scale + state.machine_free[m] - state.now)
                while not branch.done:
                    if audit == (s, a, e):
                        k, m = (-1, -1) if isinstance(action, Wait) else (local[action.order], action.machine)
                        trace.append((branch.now - state.now, k, m))
                    if isinstance(action, Dispatch):
                        o, m = action.order, action.machine
                        t = branch.problem.task_of(o, int(branch.stage[o]))
                        duration = float(branch.inst.proc_times[t, m])
                        paid[o] += duration * price[m]
                        end = branch.now + duration
                        if branch.stage[o] + 1 == inst.stage_count and end <= branch.inst.due_dates[o] + 1e-9:
                            prompt += params.scale / (params.scale + end - state.now)
                    EventEnv.step(branch, action)
                    if not branch.done:
                        snapshot = branch.public_state()
                        follow = _KnownRollout(snapshot, expert_catalog, expert_prices)
                        k, m = follow._choose(follow.stages, follow.ready, follow.free, branch.now, expert)
                        if k < 0:
                            action = Wait()
                        else:
                            public_index = next(i for i, j in follow.local.items() if j == k)
                            action = Dispatch(int(snapshot.original_ids[public_index]), m)
                good = branch.order_outcome[targets] == 1
                count = int(good.sum())
                consumed = float(paid.sum())
                clearance = np.dot(price, np.maximum(branch.machine_free_at - state.now, 0.0))
                value = count + 0.12 * prompt - params.pressure * (0.8 * consumed + 0.2 * clearance)
                output[s, a, e] = (count, value, paid[targets[~good]].sum(), consumed,
                                   good[len(active):].sum(), clearance)
    return output, np.asarray(trace).reshape(-1, 3)


def add_scenario_features(state, catalog, features):
    draws = paired_futures(state, catalog)
    outcomes, _ = scenario_outcomes(state, catalog, draws)
    # Select the continuation expert using its average over all shared futures.
    # That single expert is used for an action's entire return distribution.
    mean_values = outcomes[:, :, :, 1].mean(axis=0)
    experts = np.argmax(mean_values, axis=1)
    selected = outcomes[:, np.arange(len(experts)), experts, :]
    count = selected[:, :, 0]
    known = np.count_nonzero((state.status == WAITING) | (state.status == IN_PROCESS))
    total = (known + draws.count)[:, None]
    ratio = count / total
    paired = count - count.mean(axis=1, keepdims=True)
    prior = 0.75 * mean_values.max(axis=1) + 0.25 * np.median(mean_values, axis=1)
    features[:, PRIOR_INDEX] = prior - prior.mean()
    features[:, 29] = ratio.mean(axis=0)
    features[:, 30] = ratio.min(axis=0)
    features[:, 31] = ratio.max(axis=0)
    features[:, 32] = paired.mean(axis=0)
    features[:, 33] = paired.min(axis=0)
    features[:, 34] = (count == count.max(axis=1, keepdims=True)).mean(axis=0)
    features[:, 35] = paired.std(axis=0)
    features[:, 36] = (selected[:, :, 2] / total).mean(axis=0)
    features[:, 37] = (selected[:, :, 3] / total).mean(axis=0)
    with_future = draws.count > 0
    if with_future.any():
        features[:, 38] = (selected[with_future, :, 4] / draws.count[with_future, None]).mean(axis=0)
    features[:, 39] = (selected[:, :, 5] / total).mean(axis=0)
