"""One conditional policy-improvement step inside each paired event continuation."""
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

from agent.recourse_features import FEATURE_DIM, PRIOR_INDEX, _local_features, feature_names, public_catalog
from agent.recourse_scenarios import EXPERTS, _Inputs, _context, _prices, paired_futures
from environment.env import IN_PROCESS, WAITING
from environment.public import PublicSchedulingState


tree_feature_names = feature_names[:29] + (
    "mean_on_time", "lower_two_on_time", "best_on_time", "mean_paired_advantage",
    "lower_two_paired_advantage", "best_action_share", "paired_advantage_sd",
    "mean_wasted", "mean_busy", "future_on_time", "conditional_known_count_gain",
)


@lru_cache(maxsize=1)
def _tree_kernel():
    source = Path(__file__).with_name("recourse_tree_kernel.cpp")
    base = source.with_name("recourse_kernel.cpp")
    fingerprint = hashlib.sha256(source.read_bytes() + base.read_bytes()).hexdigest()[:20]
    windows = sys.platform == "win32"
    target = source.parents[1] / "result" / "drl_epoch_pilot" / "build" / (
        f"tree_{fingerprint}_{ctypes.sizeof(ctypes.c_void_p) * 8}" + (".dll" if windows else ".so")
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
    run = ctypes.CDLL(str(target)).tree_evaluate
    run.argtypes = [ctypes.POINTER(_Inputs), ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    run.restype = ctypes.c_int
    return run


def tree_outcomes(state, catalog, draws=None, audit=None, reference=False):
    """Return per-draw/action/expert outcomes, optional trace, and search counts."""
    if draws is None:
        draws = paired_futures(state, catalog)
    params, arrays, active = _context(state, catalog, draws)
    kernel = None if reference else _tree_kernel()
    if kernel is None:
        return _reference(state, catalog, draws, params, active, audit)
    out = np.empty((params.draws, params.actions, len(EXPERTS), 9))
    trace = np.empty((2 * (params.known + params.future_limit) * params.stages + params.machines + 8, 3))
    prefixes, branches = ctypes.c_int(), ctypes.c_int()
    key = (-1, -1, -1) if audit is None else audit
    length = kernel(ctypes.byref(params), out.ctypes.data, *key, trace.ctypes.data, len(trace),
                    ctypes.byref(prefixes), ctypes.byref(branches))
    if length < 0:
        raise RuntimeError(f"invalid conditional event trajectory (native status {length})")
    return out, trace[:length], dict(outer=int(np.prod(out.shape[:3])), inner=branches.value,
                                     unique_prefixes=prefixes.value)


def _contested(raw):
    orders, machines = set(), set()
    for t, m, o in raw:
        if t < 0 or m in machines or o in orders:
            return True
        machines.add(m)
        orders.add(o)
    return False


def _reference(state, catalog, draws, params, active, audit):
    """Independent continuation with the official simulator's legal actions at every event."""
    from agent.dispatch_redesign import _KnownRollout, _Prices, _catalog as legacy_catalog
    from environment.env import SchedulingEnv as EventEnv
    from environment.interfaces import Dispatch, Wait

    inst = state.instance
    blob = catalog.durations.tobytes()
    shop = legacy_catalog(catalog.durations.shape, inst.stage_count, blob)
    _, machine_price, tails, takt = _prices(catalog.durations.shape, tuple(inst.machines_per_stage), blob)
    prices = _Prices(machine_price, tails, takt)
    output = np.empty((params.draws, params.actions, len(EXPERTS), 9))
    trace, branch_count = [], 0
    for s, new in enumerate(draws.count):
        targets = np.r_[active, np.arange(len(state.status), len(state.status) + new)]
        local = {int(o): k for k, o in enumerate(targets)}
        for a, (task, machine, order) in enumerate(state.raw_actions):
            for e, expert in enumerate(EXPERTS):
                env = state.fork(draws.product[s, :new], state.now + draws.arrival[s, :new],
                                 state.now + draws.due[s, :new])
                action = Wait() if task < 0 else Dispatch(order, machine)
                cost = np.zeros(len(env.status))
                prompt = 0.0
                for m, o in enumerate(state.machine_busy):
                    if (o >= 0 and state.stage[o] + 1 == inst.stage_count
                            and state.machine_free[m] <= inst.due_dates[o] + 1e-9):
                        prompt += params.scale / (params.scale + state.machine_free[m] - state.now)
                gain, changed, searched = 0, False, False
                while not env.done:
                    if audit == (s, a, e):
                        k, m = (-1, -1) if isinstance(action, Wait) else (local[action.order], action.machine)
                        trace.append((env.now - state.now, k, m))
                    if isinstance(action, Dispatch):
                        o, m = action.order, action.machine
                        t = env.problem.task_of(o, int(env.stage[o]))
                        d = float(env.inst.proc_times[t, m])
                        cost[o] += d * machine_price[m]
                        finish = env.now + d
                        if env.stage[o] + 1 == inst.stage_count and finish <= env.inst.due_dates[o] + 1e-9:
                            prompt += params.scale / (params.scale + finish - state.now)
                    EventEnv.step(env, action)
                    if env.done:
                        break
                    public = env.public_state()
                    rule = _KnownRollout(public, shop, prices)
                    rule.pressure = params.pressure
                    chosen = rule._choose(rule.stages.copy(), rule.ready, rule.free, env.now, expert)
                    if not searched and _contested(public.raw_actions):
                        # Each inner candidate is replayed only on public's active
                        # orders, including those released by ongoing operations.
                        anchor = chosen
                        alternatives = [(-1, -1) if t < 0 else (rule.local[o], m) for t, m, o in public.raw_actions]
                        # Native enumeration is by current local order and machine.
                        alternatives.sort(key=lambda x: (x[0] < 0, x))
                        quality = {}
                        for b in alternatives:
                            v, count = rule.evaluate(b, expert)
                            quality[b] = (count, v, b == anchor)
                        chosen = max(alternatives, key=quality.get)
                        gain = quality[chosen][0] - quality[anchor][0]
                        changed, searched = chosen != anchor, True
                        branch_count += len(alternatives)
                    k, m = chosen
                    if k < 0:
                        action = Wait()
                    else:
                        public_o = next(o for o, local_k in rule.local.items() if local_k == k)
                        action = Dispatch(int(public.original_ids[public_o]), m)
                good = env.order_outcome[targets] == 1
                count = int(good.sum())
                consumed = cost.sum()
                clearance = np.dot(machine_price, np.maximum(env.machine_free_at - state.now, 0.0))
                value = count + 0.12 * prompt - params.pressure * (0.8 * consumed + 0.2 * clearance)
                output[s, a, e] = (count, value, cost[targets[~good]].sum(), consumed,
                                    good[len(active):].sum(), clearance, gain, changed, searched)
    return output, np.asarray(trace).reshape(-1, 3), dict(outer=int(np.prod(output.shape[:3])),
                                                           inner=branch_count, unique_prefixes=None)


def encode_tree(state: PublicSchedulingState) -> np.ndarray:
    """Return [legal action, 40] float32 with a centered prior and paired lower-tail statistics."""
    if not isinstance(state, PublicSchedulingState):
        raise TypeError("encode_tree expects PublicSchedulingState")
    if not state.raw_actions:
        return np.empty((0, FEATURE_DIM), dtype=np.float32)
    catalog = public_catalog(state)
    features = _local_features(state, catalog)
    draws = paired_futures(state, catalog)
    results, _, _ = tree_outcomes(state, catalog, draws)
    mean_values = results[:, :, :, 1].mean(axis=0)
    experts = np.argmax(mean_values, axis=1)
    chosen = results[:, np.arange(len(experts)), experts, :]
    count = chosen[:, :, 0]
    known = np.count_nonzero((state.status == WAITING) | (state.status == IN_PROCESS))
    total = (known + draws.count)[:, None]
    ratio = count / total
    paired = count - count.mean(axis=1, keepdims=True)
    prior = 0.75 * mean_values.max(axis=1) + 0.25 * np.median(mean_values, axis=1)
    features[:, PRIOR_INDEX] = prior - prior.mean()
    features[:, 29] = ratio.mean(axis=0)
    features[:, 30] = np.sort(ratio, axis=0)[:2].mean(axis=0)
    features[:, 31] = ratio.max(axis=0)
    features[:, 32] = paired.mean(axis=0)
    features[:, 33] = np.sort(paired, axis=0)[:2].mean(axis=0)
    features[:, 34] = (count == count.max(axis=1, keepdims=True)).mean(axis=0)
    features[:, 35] = paired.std(axis=0)
    features[:, 36] = (chosen[:, :, 2] / total).mean(axis=0)
    features[:, 37] = (chosen[:, :, 3] / total).mean(axis=0)
    with_future = draws.count > 0
    if with_future.any():
        features[:, 38] = (chosen[with_future, :, 4] / draws.count[with_future, None]).mean(axis=0)
    features[:, 39] = chosen[:, :, 6].mean(axis=0)
    return features
