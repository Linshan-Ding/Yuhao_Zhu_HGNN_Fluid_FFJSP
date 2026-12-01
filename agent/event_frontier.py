"""Known-order value and the marginal cost of serving short-horizon arrival probes."""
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

from agent.dispatch_redesign import _Prices, _fluid_prices
from agent.recourse_features import FEATURE_DIM, PRIOR_INDEX, _local_features, feature_names, public_catalog
from agent.recourse_scenarios import EXPERTS, _Inputs, _Scenarios, _context
from environment.public import PublicSchedulingState


frontier_feature_names = feature_names[:28] + (
    "centered_known_planner_value", "expected_extra_fulfillments", "tagged_arrival_success",
    "known_orders_displaced", "first_stage_release_delay", "downstream_release_delay",
    "tagged_isolated_slack", "extra_scarce_machine_work", "extra_wasted_work",
    "outstanding_work_at_arrival", "lower_tail_marginal_advantage", "centered_arrival_value_correction",
)


@lru_cache(maxsize=32)
def _anchor_prices(shape, sizes, blob):
    """The original planner's routing dual, analytically on unique one/two-machine optima."""
    stages = len(sizes)
    if max(sizes) > 2:
        return _fluid_prices(shape, stages, blob)
    cube = np.frombuffer(blob, dtype=np.float64).reshape(-1, stages, shape[1])
    offsets = np.r_[0, np.cumsum(sizes)]
    peaks, duals = [], []
    for j, size in enumerate(sizes):
        table = cube[:, j, offsets[j]:offsets[j + 1]]
        if size == 1:
            peaks.append(float(table.mean()))
            duals.append(np.ones((1, 1)))
        else:
            both = table[(table > 0).all(axis=1)]
            x = np.unique(np.r_[0.0, both[:, 1] / both.sum(axis=1), 1.0])
            trial = np.column_stack((x, 1.0 - x))
            value = np.where(table > 0, trial[:, None, :] * table, np.inf).min(axis=2).mean(axis=1)
            peak = float(value.max())
            peaks.append(peak)
            duals.append(trial[np.isclose(value, peak, atol=1e-12, rtol=1e-10)])
    bottlenecks = np.flatnonzero(np.isclose(peaks, max(peaks), atol=1e-12, rtol=1e-10))
    j = int(bottlenecks[0])
    if len(bottlenecks) > 1 or len(duals[j]) > 1:
        # The original LP resolves nonunique dual optima. Use exactly its convention.
        return _fluid_prices(shape, stages, blob)
    takt = peaks[j]
    unit = np.zeros(shape[1])
    unit[offsets[j]:offsets[j + 1]] = duals[j][0] / takt
    mean_route = np.where(cube > 0, cube, np.inf).min(axis=2).sum(axis=1).mean()
    unit = 0.85 * unit + 0.15 / mean_route
    work = np.where(cube > 0, cube * unit, np.inf).min(axis=2)
    tail = np.zeros((len(cube), stages + 1))
    tail[:, :-1] = np.cumsum(work[:, ::-1], axis=1)[:, ::-1]
    return _Prices(unit, tail, takt)


def _price_for(state, catalog):
    return _anchor_prices(catalog.durations.shape, tuple(state.instance.machines_per_stage),
                          catalog.durations.tobytes())


def frontier_design(state, catalog):
    """Poisson mass for 0, 1 and 2-or-more arrivals over a public release-time horizon.

    The 1-arrival group crosses every product with early and late release probes.
    Two stratified pairs approximate the 2-or-more group. The true stream length,
    unrevealed order records and generator metadata play no role.
    """
    inst = state.instance
    prices = _price_for(state, catalog)
    products = inst.product_count
    seen = inst.order_product
    age = state.now - inst.arrival_times.min()
    gap = (age + 4.0 * prices.takt) / (len(seen) + 3.0)
    busy = state.machine_busy >= 0
    typical = float(np.median(catalog.fast))
    release = float(np.min(state.machine_free[busy] - state.now)) if busy.any() else typical
    horizon = float(np.clip((typical + release) / 2.0, 0.65 * gap, 1.65 * gap))
    rate_time = horizon / gap
    p0 = np.exp(-rate_time)
    p1 = p0 * rate_time
    counts = np.bincount(seen, minlength=products)
    mix = (counts + 1.0) / (len(seen) + products)
    ratios = (inst.due_dates - inst.arrival_times) / catalog.remaining[seen, 0]
    pooled = float(np.mean(ratios))
    allowance = (np.bincount(seen, weights=ratios, minlength=products) + 3.0 * pooled) / (counts + 3.0)
    n = 1 + 2 * products + 2
    size = np.r_[0, np.ones(2 * products), 2, 2].astype(np.int32)
    product = np.zeros((n, 2), dtype=np.int32)
    arrival = np.zeros((n, 2))
    due = np.zeros_like(arrival)
    weights = np.r_[p0, np.repeat(p1 * mix / 2.0, 2), np.repeat((1.0 - p0 - p1) / 2.0, 2)]
    for r in range(products):
        start = 1 + 2 * r
        product[start:start + 2, 0] = r
        arrival[start:start + 2, 0] = (0.25 * horizon, 0.75 * horizon)
        due[start:start + 2, 0] = arrival[start:start + 2, 0] + allowance[r] * catalog.remaining[r, 0]
    cdf = np.cumsum(mix)
    phase = (len(seen) * 0.61803398875 + age / max(state.t_ref, 1e-9) * 0.14142135624) % 1.0
    for burst in range(2):
        s = n - 2 + burst
        q = (phase + np.array([0.25 + 0.5 * burst, 0.75 - 0.5 * burst])) % 1.0
        product[s] = np.searchsorted(cdf, q, side="right")
        arrival[s] = (horizon / 3.0, 2.0 * horizon / 3.0)
        due[s] = arrival[s] + allowance[product[s]] * catalog.remaining[product[s], 0]
    return _Scenarios(size, product, arrival, due), weights


@lru_cache(maxsize=1)
def _kernel():
    source = Path(__file__).with_name("event_frontier_kernel.cpp")
    base = source.with_name("recourse_kernel.cpp")
    identity = hashlib.sha256(source.read_bytes() + base.read_bytes()).hexdigest()[:20]
    windows = sys.platform == "win32"
    target = source.parents[1] / "result" / "drl_epoch_pilot" / "build" / (
        f"frontier_{identity}_{ctypes.sizeof(ctypes.c_void_p) * 8}" + (".dll" if windows else ".so")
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
    run = ctypes.CDLL(str(target)).frontier_evaluate
    run.argtypes = [ctypes.POINTER(_Inputs), ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    run.restype = ctypes.c_int
    return run


def frontier_outcomes(state, catalog=None, draws=None, audit=None, reference=False):
    """Return [probe, root action, expert, metric], an optional trace and exact work counts."""
    if catalog is None:
        catalog = public_catalog(state)
    if draws is None:
        draws, _ = frontier_design(state, catalog)
    params, arrays, active = _context(state, catalog, draws)
    prices = _price_for(state, catalog)
    params.price = prices.machine.ctypes.data
    params.cost_tail = prices.tail.ctypes.data
    rho = (len(state.status) + 3.0) * prices.takt / (state.now - state.instance.arrival_times.min() + 4 * prices.takt)
    params.pressure = 0.8 * rho / (1.0 + rho)
    kernel = None if reference else _kernel()
    if kernel is None:
        out, trace = _reference(state, catalog, draws, params, prices, active, audit)
    else:
        out = np.empty((params.draws, params.actions, len(EXPERTS), 11))
        trace = np.empty((2 * (params.known + params.future_limit) * params.stages + params.machines + 8, 3))
        key = (-1, -1, -1) if audit is None else audit
        length = kernel(ctypes.byref(params), out.ctypes.data, *key, trace.ctypes.data, len(trace))
        if length < 0:
            raise RuntimeError("frontier event trajectory exceeded the audit trace capacity")
        trace = trace[:length]
    return out, trace, dict(rollouts=int(np.prod(out.shape[:3])), arrival_observations=int(out[..., 10].sum()))


def _observe(catalog, prices, product, time, due, free, scale):
    end = time
    delay = []
    for j, (machines, times) in enumerate(zip(catalog.stage_machines, catalog.stage_times)):
        end = float(np.min(np.maximum(end, free[machines]) + times[product]))
        delay.append(end - time - (catalog.remaining[product, 0] - catalog.remaining[product, j + 1]))
    return np.array([max(delay[0], 0.0) / scale, max(delay[-1] - delay[0], 0.0) / scale,
                     (due - end) / scale, np.dot(prices.machine, np.maximum(free - time, 0.0))])


def _reference(state, catalog, draws, params, prices, active, audit):
    from agent.dispatch_redesign import _KnownRollout, _catalog as legacy_catalog
    from environment.env import SchedulingEnv as EventEnv
    from environment.interfaces import Dispatch, Wait

    inst = state.instance
    shop = legacy_catalog(catalog.durations.shape, inst.stage_count, catalog.durations.tobytes())
    out = np.zeros((params.draws, params.actions, len(EXPERTS), 11))
    trace = []
    for s, new in enumerate(draws.count):
        targets = np.r_[active, np.arange(len(state.status), len(state.status) + new)]
        local = {int(o): k for k, o in enumerate(targets)}
        for a, (task, machine, order) in enumerate(state.raw_actions):
            for e, expert in enumerate(EXPERTS):
                env = state.fork(draws.product[s, :new], state.now + draws.arrival[s, :new],
                                 state.now + draws.due[s, :new])
                action = Wait() if task < 0 else Dispatch(order, machine)
                paid = np.zeros(len(env.status))
                prompt = 0.0
                for m, o in enumerate(state.machine_busy):
                    if (o >= 0 and state.stage[o] + 1 == inst.stage_count
                            and state.machine_free[m] <= inst.due_dates[o] + 1e-9):
                        prompt += params.scale / (params.scale + state.machine_free[m] - state.now)
                frontier = np.zeros(4)
                k_probe = 0
                while not env.done:
                    if audit == (s, a, e):
                        k, m = (-1, -1) if isinstance(action, Wait) else (local[action.order], action.machine)
                        trace.append((env.now - state.now, k, m))
                    if isinstance(action, Dispatch):
                        o, m = action.order, action.machine
                        t = env.problem.task_of(o, int(env.stage[o]))
                        d = float(env.inst.proc_times[t, m])
                        paid[o] += d * prices.machine[m]
                        finish = env.now + d
                        if env.stage[o] + 1 == inst.stage_count and finish <= env.inst.due_dates[o] + 1e-9:
                            prompt += params.scale / (params.scale + finish - state.now)
                    EventEnv.step(env, action)
                    while k_probe < new and draws.arrival[s, k_probe] <= env.now - state.now + 1e-9:
                        frontier += _observe(catalog, prices, draws.product[s, k_probe], draws.arrival[s, k_probe],
                                             draws.due[s, k_probe], env.machine_free_at - state.now, params.scale)
                        k_probe += 1
                    if not env.done:
                        public = env.public_state()
                        rule = _KnownRollout(public, shop, prices)
                        k, m = rule._choose(rule.stages, rule.ready, rule.free, env.now, expert)
                        if k < 0:
                            action = Wait()
                        else:
                            o = next(o for o, local_k in rule.local.items() if local_k == k)
                            action = Dispatch(int(public.original_ids[o]), m)
                good = env.order_outcome[targets] == 1
                n = int(good.sum())
                cost = paid.sum()
                clearance = np.dot(prices.machine, np.maximum(env.machine_free_at - state.now, 0.0))
                value = n + 0.12 * prompt - params.pressure * (0.8 * cost + 0.2 * clearance)
                out[s, a, e, :6] = (n, value, paid[targets[~good]].sum(), cost, good[len(active):].sum(), clearance)
                out[s, a, e, 6:10] = frontier / max(k_probe, 1)
                out[s, a, e, 10] = k_probe
    return out, np.asarray(trace).reshape(-1, 3)


def _lower_tail(values, weights, mass=0.25):
    order = np.argsort(values, axis=0)
    sorted_values = np.take_along_axis(values, order, axis=0)
    sorted_weights = weights[order]
    before = np.cumsum(sorted_weights, axis=0) - sorted_weights
    included = np.minimum(sorted_weights, np.maximum(mass - before, 0.0))
    return (sorted_values * included).sum(axis=0) / mass


def encode_frontier(state: PublicSchedulingState) -> np.ndarray:
    """One aligned float32 action row. Index 28 contains the centered no-arrival value."""
    if not isinstance(state, PublicSchedulingState):
        raise TypeError("encode_frontier expects PublicSchedulingState")
    if not state.raw_actions:
        return np.empty((0, FEATURE_DIM), dtype=np.float32)
    catalog = public_catalog(state)
    features = _local_features(state, catalog)
    draws, weights = frontier_design(state, catalog)
    out, _, _ = frontier_outcomes(state, catalog, draws)
    # Select the best and median continuation on the no-arrival baseline, then
    # hold this mixture fixed for every paired perturbation of that same action.
    rank = np.lexsort((out[0, :, :, 0], out[0, :, :, 1]), axis=1)
    a = np.arange(len(rank))
    outcomes = 0.75 * out[:, a, rank[:, -1]] + 0.25 * out[:, a, rank[:, 1]]
    anchor = outcomes[0, :, 1]
    features[:, PRIOR_INDEX] = anchor - anchor.mean()
    w = weights[:, None]
    news = weights[1:, None] / weights[1:].sum()
    extra = outcomes[:, :, 0] - outcomes[0, :, 0]
    extra_value = (w * (outcomes[:, :, 1] - anchor)).sum(axis=0)
    future_success = outcomes[1:, :, 4]
    known_loss = outcomes[0, :, 0] - (outcomes[1:, :, 0] - future_success)
    features[:, 29] = (w * extra).sum(axis=0)
    features[:, 30] = (news * future_success / draws.count[1:, None]).sum(axis=0)
    features[:, 31] = (news * known_loss).sum(axis=0)
    features[:, 32] = (news * outcomes[1:, :, 6]).sum(axis=0)
    features[:, 33] = (news * outcomes[1:, :, 7]).sum(axis=0)
    features[:, 34] = (news * outcomes[1:, :, 8]).sum(axis=0)
    features[:, 35] = (w * (outcomes[:, :, 3] - outcomes[0, :, 3])).sum(axis=0)
    features[:, 36] = (w * (outcomes[:, :, 2] - outcomes[0, :, 2])).sum(axis=0)
    features[:, 37] = (news * outcomes[1:, :, 9]).sum(axis=0)
    features[:, 38] = _lower_tail(extra - extra.mean(axis=1, keepdims=True), weights)
    features[:, 39] = extra_value - extra_value.mean()
    return features
