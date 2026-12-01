"""Action-aligned public features for the learned dispatch policy."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from environment.env import IN_PROCESS, WAITING
from environment.public import PublicSchedulingState


feature_names = (
    "is_wait", "stage_progress", "remaining_fast_time", "processing_time",
    "extra_processing_time", "order_age", "due_window", "projected_slack",
    "completion_regret", "idle_choice_share", "machine_load_price", "priced_processing_time",
    "rival_newly_late", "rival_delayed", "rival_mean_delay", "rival_viability_loss",
    "projected_viable_share", "projected_mean_slack", "earliest_release", "busy_share",
    "log_active_orders", "arrival_pressure", "stage_queue_work", "eligible_machine_share",
    "protected_progress", "occupied_capacity", "ready_order_share", "wait_until_event",
    "recourse_prior", "scenario_mean_on_time", "scenario_worst_on_time", "scenario_best_on_time",
    "scenario_mean_advantage", "scenario_worst_advantage", "scenario_win_share",
    "scenario_return_sd", "scenario_mean_wasted", "scenario_mean_busy",
    "scenario_future_on_time", "scenario_scarce_clearance",
)
FEATURE_DIM = len(feature_names)
PRIOR_INDEX = feature_names.index("recourse_prior")


@dataclass(frozen=True)
class _Catalog:
    durations: np.ndarray
    stage_machines: tuple
    stage_times: tuple
    fast: np.ndarray
    remaining: np.ndarray
    choices: np.ndarray
    price: np.ndarray
    takt: float


@lru_cache(maxsize=32)
def _catalog(shape, stages, blob):
    proc = np.frombuffer(blob, dtype=np.float64).reshape(shape)
    products = shape[0] // stages
    cube = proc.reshape(products, stages, -1)
    stage_machines, stage_times = [], []
    for j in range(stages):
        machines = np.flatnonzero((cube[:, j] > 0).any(axis=0))
        times = cube[:, j, machines]
        stage_machines.append(machines)
        stage_times.append(np.where(times > 0, times, np.inf))
    positive = proc > 0
    eligible = np.where(positive, proc, np.inf)
    fast = eligible.min(axis=1)
    share = (fast[:, None] / eligible) ** 2
    share /= share.sum(axis=1, keepdims=True)
    load = (proc * share).sum(axis=0) / products
    price = 0.5 + 0.5 * load / max(float(load.mean()), 1e-9)
    fast = fast.reshape(products, stages)
    remaining = np.zeros((products, stages + 1))
    remaining[:, :-1] = np.cumsum(fast[:, ::-1], axis=1)[:, ::-1]
    return _Catalog(proc, tuple(stage_machines), tuple(stage_times), fast, remaining,
                    positive.sum(axis=1), price, float(load.max()))


def public_catalog(state):
    table = np.asarray(state.instance.proc_times, dtype=np.float64)
    return _catalog(table.shape, state.instance.stage_count, table.tobytes())


def _local_features(state, catalog):
    # The last row is a common reference with all currently busy operations fixed.
    raw = np.asarray(state.raw_actions, dtype=np.int64)
    actions, machines = len(raw), len(state.machine_free)
    stages = state.instance.stage_count
    scale = max(float(state.t_ref), 1e-9)
    active = np.flatnonzero((state.status == WAITING) | (state.status == IN_PROCESS))
    n = len(active)
    lookup = np.full(len(state.status), -1, dtype=np.int64)
    lookup[active] = np.arange(n)
    products = state.instance.order_product[active]
    due = state.instance.due_dates[active] - state.now
    running = state.status[active] == IN_PROCESS
    initial_stage = state.stage[active].astype(np.int64)
    next_stage = initial_stage + running
    base_free = np.maximum(state.machine_free - state.now, 0.0)
    base_ready = np.zeros(n)
    busy = np.flatnonzero(state.machine_busy >= 0)
    base_ready[lookup[state.machine_busy[busy]]] = base_free[busy]
    wake = float(base_free[busy].min()) if len(busy) else 0.0

    free = np.broadcast_to(base_free, (actions + 1, machines)).copy()
    ready = np.broadcast_to(base_ready, (actions + 1, n)).copy()
    next_op = np.broadcast_to(next_stage, (actions + 1, n)).copy()
    wait = raw[:, 0] < 0
    dispatch = np.flatnonzero(~wait)
    task, m, order = raw[dispatch].T
    k = lookup[order]
    duration = catalog.durations[task, m]
    free[dispatch, m] = duration
    ready[dispatch, k] = duration
    next_op[dispatch, k] += 1
    ready[np.flatnonzero(wait)] = np.maximum(base_ready, wake)
    for j, (ms, times) in enumerate(zip(catalog.stage_machines, catalog.stage_times)):
        start = np.maximum(ready[:, :, None], free[:, None, ms])
        earliest_finish = (start + times[products][None, :, :]).min(axis=2)
        ready = np.where(next_op <= j, earliest_finish, ready)

    slack = (due - ready) / scale
    # A quarter of a typical route interpolates the feasibility indicator around
    # its threshold. A binding action can reduce a rival's entire-route margin.
    viability = np.clip(0.5 + 2.0 * slack, 0.0, 1.0)
    decline = np.maximum(viability[-1] - viability[:-1], 0.0)
    delay = np.maximum(ready[:-1] - ready[-1], 0.0) / scale
    rival = np.ones((actions, n), dtype=bool)
    rival[dispatch, k] = False
    weights = rival / np.maximum(rival.sum(axis=1, keepdims=True), 1)

    x = np.zeros((actions, FEATURE_DIM), dtype=np.float32)
    product, stage = products[k], initial_stage[k]
    min_time = catalog.fast[product, stage]
    remaining = catalog.remaining[product, stage]
    queue = np.bincount(initial_stage[~running], weights=catalog.fast[products[~running], initial_stage[~running]],
                        minlength=stages) / scale
    stage_size = np.asarray([len(ms) for ms in catalog.stage_machines])
    eligible = catalog.durations[task] > 0
    x[:, 0] = wait
    x[dispatch, 1] = stage / max(stages - 1, 1)
    x[dispatch, 2] = remaining / scale
    x[dispatch, 3] = duration / scale
    x[dispatch, 4] = (duration - min_time) / scale
    x[dispatch, 5] = (state.now - state.instance.arrival_times[order]) / scale
    x[dispatch, 6] = due[k] / scale
    x[dispatch, 7] = slack[dispatch, k]
    x[dispatch, 8] = delay[dispatch, k]
    x[dispatch, 9] = (eligible & (state.machine_busy < 0)).sum(axis=1) / catalog.choices[task]
    x[dispatch, 10] = catalog.price[m]
    x[dispatch, 11] = duration * catalog.price[m] / scale
    x[:, 12] = (rival & (slack[-1] >= -1e-9) & (slack[:-1] < -1e-9)).sum(axis=1)
    x[:, 13] = (rival & (delay > 1e-9)).sum(axis=1)
    x[:, 14] = (weights * delay).sum(axis=1)
    x[:, 15] = (rival * decline).sum(axis=1)
    x[:, 16] = (slack[:-1] >= -1e-9).mean(axis=1)
    x[:, 17] = slack[:-1].mean(axis=1)
    x[:, 18] = wake / scale
    x[:, 19] = len(busy) / machines
    x[:, 20] = np.log1p(n)
    arrivals = state.instance.arrival_times
    x[:, 21] = (len(arrivals) + 3.0) * catalog.takt / (state.now - arrivals.min() + 4.0 * catalog.takt)
    x[dispatch, 22] = queue[stage] / stage_size[stage]
    x[dispatch, 23] = catalog.choices[task] / stage_size[stage]
    x[dispatch, 24] = viability[dispatch, k] * min_time / remaining
    x[:, 25] = (free[:-1] * catalog.price).mean(axis=1) / scale
    x[:, 26] = (~running).mean()
    x[wait, 27] = wake / scale
    # Marginal viable route progress minus the loss of other viable work.
    x[:, PRIOR_INDEX] = x[:, 24] - decline.sum(axis=1)
    return x


def encode_public(state: PublicSchedulingState, level=1) -> np.ndarray:
    """Return one float32 row per declared action, in the simulator's order."""
    if not isinstance(state, PublicSchedulingState):
        raise TypeError("encode_public expects PublicSchedulingState")
    if level not in (1, 2):
        raise ValueError("feature level must be 1 or 2")
    if not state.raw_actions:
        return np.empty((0, FEATURE_DIM), dtype=np.float32)
    catalog = public_catalog(state)
    features = _local_features(state, catalog)
    if level == 2:
        from agent.recourse_scenarios import add_scenario_features
        add_scenario_features(state, catalog, features)
    return features
