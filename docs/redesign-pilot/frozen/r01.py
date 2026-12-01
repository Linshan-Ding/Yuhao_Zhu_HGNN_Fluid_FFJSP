"""Receding-horizon dispatch using route reservations for publicly arrived orders."""
from __future__ import annotations

from bisect import insort
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from environment.env import IN_PROCESS, WAITING
from environment.interfaces import Dispatch, Wait
from environment.public import PublicSchedulingState


@dataclass(frozen=True)
class _Catalog:
    options: tuple
    remaining: np.ndarray
    prices: np.ndarray
    stage_count: int


@lru_cache(maxsize=16)
def _catalog(shape, stage_count, data):
    durations = np.frombuffer(data, dtype=np.float64).reshape(shape)
    options = []
    load = np.zeros(shape[1])
    for row in durations:
        machines = np.flatnonzero(row > 0)
        times = row[machines]
        options.append(tuple((int(m), float(t)) for m, t in zip(machines, times)))
        # Equal product weights. Faster eligible machines get more of a task's load.
        share = (times.min() / times) ** 2
        load[machines] += times * share / share.sum()
    prices = 0.5 + 0.5 * load / max(float(load.mean()), 1e-9)
    fastest = np.where(durations > 0, durations, np.inf).min(axis=1)
    fastest = fastest.reshape(-1, stage_count)
    remaining = np.zeros((len(fastest), stage_count + 1))
    remaining[:, :-1] = np.cumsum(fastest[:, ::-1], axis=1)[:, ::-1]
    return _Catalog(tuple(options), remaining, prices, stage_count)


@dataclass(frozen=True)
class _Order:
    index: int
    product: int
    stage: int       # First operation still requiring a reservation.
    ready: float     # A running operation has a known finish time.
    due: float


def _gap(intervals, start, duration):
    for left, right in intervals:
        if start + duration <= left + 1e-9:
            break
        if right > start:
            start = right
    return start


def _insert(order, catalog, available, calendars, now):
    """Return the entire route's bookings, or reject it without occupying capacity."""
    end = order.ready
    route = []
    for stage in range(order.stage, catalog.stage_count):
        earliest = max(now, end)
        task = order.product * catalog.stage_count + stage
        choices = []
        for machine, duration in catalog.options[task]:
            start = _gap(calendars[machine], max(available[machine], earliest), duration)
            choices.append((start + duration, duration * catalog.prices[machine], machine, start))
        end, cost, machine, start = min(choices)
        if end + catalog.remaining[order.product, stage + 1] > order.due + 1e-9:
            return None
        route.append((machine, start, end, cost))
    return (end, route) if end <= order.due + 1e-9 else None


def _project(orders, catalog, available, start, now, scale, initial_cost):
    calendars = [[] for _ in available]
    count, margin, capacity = 0, 0.0, initial_cost
    for order in orders:
        proposal = _insert(order, catalog, available, calendars, start)
        if proposal is None:
            continue
        finish, route = proposal
        for machine, left, right, cost in route:
            insort(calendars[machine], (left, right))
            capacity += cost
        count += 1
        margin += min((order.due - finish) / scale, 1.0)
        margin += 1.0 / (1.0 + (finish - now) / scale)
    return count, margin - capacity / scale


class ReservationPolicy:
    """Evaluate every declared action by inserting complete known routes into gaps.

    The continuation is a scheduling surrogate. It can leave idle gaps for an
    admitted order. Only the candidate first action is executed. Later decisions
    replan over the simulator's legal actions after observing any arrivals.
    """

    def act_public(self, state: PublicSchedulingState) -> Dispatch | Wait:
        if not isinstance(state, PublicSchedulingState):
            raise TypeError("ReservationPolicy expects PublicSchedulingState")
        if not state.raw_actions:
            raise ValueError("a dispatch decision requires at least one legal action")
        if len(state.raw_actions) == 1:
            return self._action(state, state.raw_actions[0])

        instance = state.instance
        times = np.asarray(instance.proc_times, dtype=np.float64)
        catalog = _catalog(times.shape, instance.stage_count, times.tobytes())
        now = float(state.now)
        release = {int(order): float(state.machine_free[machine])
                   for machine, order in enumerate(state.machine_busy) if order >= 0}
        orders = {}
        for i in np.flatnonzero((state.status == WAITING) | (state.status == IN_PROCESS)):
            running = state.status[i] == IN_PROCESS
            orders[int(i)] = _Order(int(i), int(instance.order_product[i]),
                                    int(state.stage[i]) + int(running),
                                    release[int(i)] if running else now, float(instance.due_dates[i]))
        available = np.maximum(state.machine_free, now)
        scale = max(float(state.t_ref), 1e-9)

        def score(raw):
            task, machine, index = raw
            start, cost = now, 0.0
            free = available
            jobs = orders
            if task < 0:
                # An unseen arrival may interrupt the wait in the real system.
                start = min(release.values())
            else:
                job = orders[index]
                duration = float(times[task, machine])
                finish = now + duration
                free = available.copy()
                free[machine] = finish
                cost = duration * catalog.prices[machine]
                jobs = orders.copy()
                jobs[index] = _Order(index, job.product, job.stage + 1, finish, job.due)

            works = {j.index: float(catalog.remaining[j.product, j.stage]) for j in jobs.values()}
            by_due = sorted(jobs.values(), key=lambda j: (j.due, works[j.index], j.ready))
            by_work = sorted(jobs.values(), key=lambda j: (works[j.index], j.due, j.ready))
            by_slack = sorted(jobs.values(), key=lambda j: (j.due - j.ready - works[j.index], j.due))
            unique = {}
            for seq in (by_due, by_work, by_slack):
                key = tuple(j.index for j in seq)
                if key not in unique:
                    unique[key] = _project(seq, catalog, free, start, now, scale, cost)
            outcomes = list(unique.values())
            best_count, best_quality = max(outcomes)
            # If multiple schedules admit equally many orders, prefer capacity
            # efficiency and slack. A shorter first commitment breaks exact ties.
            mean_count = sum(c for c, _ in outcomes) / len(outcomes)
            return best_count, mean_count, best_quality, int(task >= 0), -cost

        return self._action(state, max(state.raw_actions, key=score))

    @staticmethod
    def _action(state, raw):
        task, machine, order = raw
        return Wait() if task < 0 else Dispatch(int(state.original_ids[order]), int(machine))
