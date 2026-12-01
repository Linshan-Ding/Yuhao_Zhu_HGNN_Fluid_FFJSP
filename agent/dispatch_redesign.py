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


@dataclass(frozen=True)
class _Prices:
    """The congested shop's marginal time prices, in units of a typical order."""

    machine: np.ndarray
    tail: np.ndarray
    takt: float


@lru_cache(maxsize=16)
def _fluid_prices(shape, stages, data):
    from scipy.optimize import linprog

    durations = np.frombuffer(data, dtype=np.float64).reshape(shape)
    catalog = _catalog(shape, stages, data)
    products = shape[0] // stages
    tasks, machines = np.nonzero(durations > 0)
    n = len(tasks)
    eq = np.zeros((shape[0], n + 1))
    eq[tasks, np.arange(n)] = 1.0
    ub = np.zeros((shape[1], n + 1))
    ub[machines, np.arange(n)] = durations[tasks, machines]
    ub[:, -1] = -1.0
    obj = np.zeros(n + 1)
    obj[-1] = 1.0
    sol = linprog(obj, A_ub=ub, b_ub=np.zeros(shape[1]), A_eq=eq,
                  b_eq=np.full(shape[0], 1.0 / products), bounds=(0, None), method="highs")
    if not sol.success:
        raise ValueError(f"public catalog has no fractional routing solution: {sol.message}")
    # An extra unit of wall time on a binding machine displaces typical orders.
    # The small all-machine term also values speed off the limiting stage.
    mean_route = float(catalog.remaining[:, 0].mean())
    unit = 0.85 * np.maximum(-sol.ineqlin.marginals, 0.0) / sol.fun
    unit += 0.15 / mean_route
    task_costs = [min(unit[m] * d for m, d in options) for options in catalog.options]
    task_costs = np.asarray(task_costs).reshape(products, stages)
    tail = np.zeros((products, stages + 1))
    tail[:, :-1] = np.cumsum(task_costs[:, ::-1], axis=1)[:, ::-1]
    return _Prices(unit, tail, float(sol.fun))


class _KnownRollout:
    """Nonpreemptive event trajectories for orders in a single public snapshot."""

    def __init__(self, state, catalog, prices):
        self.catalog, self.prices = catalog, prices
        self.origin = float(state.now)
        self.scale = max(float(state.t_ref), 1e-9)
        self.allow_wait = bool(state.cfg["action_space"]["allow_noop"])
        active = np.flatnonzero((state.status == WAITING) | (state.status == IN_PROCESS))
        self.local = {int(o): k for k, o in enumerate(active)}
        self.products = state.instance.order_product[active].tolist()
        self.due = state.instance.due_dates[active].tolist()
        self.free = np.maximum(state.machine_free, self.origin).tolist()
        self.stages = state.stage[active].tolist()
        self.ready = [self.origin] * len(active)
        for m, order in enumerate(state.machine_busy):
            if order >= 0:
                k = self.local[int(order)]
                self.stages[k] += 1
                self.ready[k] = self.free[m]
        # Estimate pressure using arrival history with four prior interarrival
        # gaps at the catalog's nominal capacity. No stream length is assumed.
        arrived = state.instance.arrival_times
        history = self.origin - float(arrived.min())
        rate = (len(arrived) - 1 + 4.0) / (history + 4.0 * prices.takt)
        rho = rate * prices.takt
        self.pressure = 0.8 * rho / (1.0 + rho)

    def _finish(self, product, stage, release, free):
        end = release
        stages = self.catalog.stage_count
        for j in range(stage, stages):
            options = self.catalog.options[product * stages + j]
            end = min(max(end, free[m]) + d for m, d in options)
        return end

    def _choose(self, stages, ready, free, now, expert):
        last = self.catalog.stage_count
        best, fallback, wait_available = None, None, False
        for k, (product, stage) in enumerate(zip(self.products, stages)):
            if stage == last or ready[k] > now + 1e-9:
                continue
            options = self.catalog.options[product * last + stage]
            if now + self.catalog.remaining[product, stage] > self.due[k]:
                stages[k] = last
                continue
            ideal = min(max(now, free[m]) + d for m, d in options)
            idle = [(m, d) for m, d in options if free[m] <= now + 1e-9]
            if not idle:
                continue
            best_idle = now + min(d for _, d in idle)
            wait_available |= self.allow_wait and ideal + 1e-9 < best_idle
            for m, duration in idle:
                end = now + duration
                finish = self._finish(product, stage + 1, end, free)
                excess = max(end - ideal, 0.0) / self.scale
                unit_cost = duration * self.prices.machine[m]
                margin = (self.due[k] - finish) / self.scale
                remaining = (finish - now) / self.scale
                rescue = (margin < -1e-9, unit_cost, duration, k, m)
                if fallback is None or rescue < fallback:
                    fallback = rescue
                if margin < -1e-9:
                    continue
                if expert == "urgency":
                    # Urgent viable routes, avoiding avoidable delay at this stage.
                    score = margin + 2.0 * excess + 0.25 * unit_cost
                elif expert == "work":
                    score = remaining + excess + 0.25 * unit_cost
                else:
                    # Protect the scarce work still needed to collect a whole reward.
                    score = unit_cost + self.prices.tail[product, stage + 1] + 0.4 * remaining + excess
                # Only the urgency expert will fill a clearly dominated idle
                # assignment. The others first seek an independent useful start.
                delayed = expert != "urgency" and end > ideal + 1e-9
                key = (delayed, score, self.due[k], duration, k, m)
                if best is None or key < best:
                    best = key
        if best is not None and (not best[0] or not wait_available):
            return best[-2], best[-1]
        if wait_available:
            return -1, -1
        return None if fallback is None else (fallback[-2], fallback[-1])

    def evaluate(self, first, expert):
        stages, ready, free = self.stages.copy(), self.ready.copy(), self.free.copy()
        now, count, prompt, consumed = self.origin, 0, 0.0, 0.0
        action = first
        while True:
            if action is None or action[0] < 0:
                events = [t for t in free if t > now + 1e-9]
                if not events:
                    break
                now = min(events)
            else:
                k, machine = action
                stage = stages[k]
                task = self.products[k] * self.catalog.stage_count + stage
                duration = next(d for m, d in self.catalog.options[task] if m == machine)
                end = now + duration
                free[machine] = ready[k] = end
                stages[k] += 1
                consumed += duration * self.prices.machine[machine]
                if stages[k] == self.catalog.stage_count and end <= self.due[k] + 1e-9:
                    count += 1
                    prompt += self.scale / (self.scale + end - self.origin)
            action = self._choose(stages, ready, free, now, expert)
        # Capacity consumption and the time until scarce machines clear distinguish
        # actions whose known-order return is the same or nearly the same.
        clearance = sum(p * (t - self.origin) for p, t in zip(self.prices.machine, free))
        value = count + 0.12 * prompt - self.pressure * (0.8 * consumed + 0.2 * clearance)
        return value, count


class LegalRolloutPolicy:
    """Roll out each legal first move with three complementary dispatch experts."""

    def act_public(self, state: PublicSchedulingState) -> Dispatch | Wait:
        if not isinstance(state, PublicSchedulingState) or not state.raw_actions:
            raise ValueError("LegalRolloutPolicy expects a public decision state")
        if len(state.raw_actions) == 1:
            return ReservationPolicy._action(state, state.raw_actions[0])
        instance = state.instance
        times = np.asarray(instance.proc_times, dtype=np.float64)
        key = times.shape, instance.stage_count, times.tobytes()
        rollout = _KnownRollout(state, _catalog(*key), _fluid_prices(*key))

        def score(raw):
            task, machine, index = raw
            first = (-1, -1) if task < 0 else (rollout.local[index], machine)
            values = sorted(rollout.evaluate(first, expert) for expert in ("urgency", "work", "capacity"))
            return 0.75 * values[-1][0] + 0.25 * values[1][0], values[-1][1], int(task >= 0)

        return ReservationPolicy._action(state, max(state.raw_actions, key=score))
