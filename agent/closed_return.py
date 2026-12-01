"""Action-aligned terminal counts under a causal receding-horizon beam policy."""
import ctypes
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from agent.event_frontier import _price_for
from agent.neural_continuation import _prepare
from agent.paired_option_value import _nodes, _predict
from agent.recourse_features import public_catalog
from agent.recourse_scenarios import _Inputs, _Scenarios
from environment.env import WAITING, IN_PROCESS
from environment.public import PublicSchedulingState

WORK_NAMES = ('root_branches', 'simulator_steps', 'logical_steps', 'competitive_calls', 'beam_queries',
              'public_choice_hits', 'beam_expanded', 'beam_expert_completions', 'same_world_joins',
              'saved_simulator_steps', 'forced_or_disjoint', 'beam_model_dispatches', 'beam_model_waits')


@dataclass(frozen=True)
class ClosedBatch:
    counts: np.ndarray
    margins: np.ndarray
    work: dict
    trace: np.ndarray


def _metered_source(path):
    """Add passive per-thread measurements at the frozen planner's single step entry."""
    source = path.read_text(encoding='utf-8')
    hook = 'bool step(const Inputs& in, Position& pos, Action action) {\n'
    if source.count(hook) != 1:
        raise RuntimeError('The frozen beam step signature changed; validate the action counters')
    definition = ('#include <cstdint>\nnamespace closed_return_meter {\n'
                  'thread_local std::int64_t dispatches=0, waits=0;\n}\n')
    increments = ('    if (action.order >= 0) ++closed_return_meter::dispatches;\n'
                  '    else if (action.order == -1) ++closed_return_meter::waits;\n')
    return definition + source.replace(hook,hook+increments)


@lru_cache(maxsize=1)
def warm_native():
    """Compile/load the native C++17 evaluator, cached by all three source hashes."""
    agent = Path(__file__).resolve().parent
    src = agent / 'closed_return_kernel.cpp'
    instrumented = _metered_source(agent/'belief_beam_kernel.cpp')
    fingerprint = hashlib.sha256(src.read_bytes()+instrumented.encode('utf-8')+
                                 (agent/'recourse_kernel.cpp').read_bytes()).hexdigest()[:20]
    windows = os.name == 'nt'
    suffix = '.dll' if windows else '.so'
    target = agent.parent / 'result' / 'drl_epoch_pilot' / 'build' / f'closed_return_{fingerprint}_{ctypes.sizeof(ctypes.c_void_p)*8}{suffix}'
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        cc = shutil.which('g++') or shutil.which('clang++')
        if cc is None:
            raise RuntimeError('The closed-return backend needs a C++17 compiler on PATH')
        fd, temp = tempfile.mkstemp(suffix=suffix, dir=target.parent)
        os.close(fd)
        try:
            flags = ['-static', '-s'] if windows else ['-fPIC']
            with tempfile.TemporaryDirectory(dir=target.parent) as include:
                header = Path(include)/'closed_instrumented_beam.hpp'
                header.write_text(instrumented,encoding='utf-8')
                args = [cc, '-std=c++17', '-O3', '-shared', *flags, '-I', include, '-I', str(agent), str(src), '-o', temp]
                build = subprocess.run(args, text=True, capture_output=True)
            if build.returncode:
                raise RuntimeError(f'Could not build the closed-return backend: {build.stderr}')
            if not target.is_file():
                try:
                    os.replace(temp, target)
                except PermissionError:
                    if not target.is_file():
                        raise
        finally:
            Path(temp).unlink(missing_ok=True)
    i, d, p = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
    kernel = ctypes.CDLL(str(target)).closed_beam_batch
    kernel.argtypes = [ctypes.POINTER(_Inputs), p, i, d, d, d, i, d, i, i, i, i, i, i, i, p, p, p, i]
    kernel.restype = i
    return kernel


def _indices(values, size, name, distinct=False):
    array = np.asarray(list(values))
    if array.ndim != 1 or not len(array) or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f'{name} must be a nonempty list of integer indices')
    if np.any(array<0) or np.any(array>=size) or (distinct and len(set(array))!=len(array)):
        raise ValueError(f'{name} contains out-of-range or repeated indices')
    return array.astype(np.int64)


def _worlds(state, draws, rows):
    n = np.asarray(draws.count)
    p, a, d = (np.asarray(v) for v in (draws.product, draws.arrival, draws.due))
    if (n.ndim!=1 or p.ndim!=2 or len(p)!=len(n) or p.shape!=a.shape or a.shape!=d.shape
            or not np.issubdtype(n.dtype,np.integer) or not np.issubdtype(p.dtype,np.integer)):
        raise ValueError('Scenario counts, products, arrival times and due dates have incompatible dimensions')
    rows = _indices(range(len(n)) if rows is None else rows, len(n), 'rows')
    n, p, a, d = n[rows], p[rows], a[rows], d[rows]
    if np.any(n<0) or np.any(n>p.shape[1]):
        raise ValueError('Each scenario must specify a valid number of future orders')
    used = np.arange(p.shape[1])[None, :] < n[:, None]
    if (np.any(p[used]<0) or np.any(p[used]>=state.instance.product_count)
            or not np.isfinite(a[used]).all() or not np.isfinite(d[used]).all()
            or np.any(state.now + a[used] <= state.now + 1e-9)):
        raise ValueError('Explicit scenarios must have valid products, finite deadlines and new arrivals after the root')
    return _Scenarios(np.ascontiguousarray(n,dtype=np.int32),np.ascontiguousarray(p,dtype=np.int32),
                      np.ascontiguousarray(state.now+a,dtype=np.float64),np.ascontiguousarray(state.now+d,dtype=np.float64))


def closed_futures(state, seed):
    """Generate two independent scrambles of four shared futures from arrived observations.

    All eight rows are stochastic scenarios. The relative order of draws is
    scramble-major, and arrival/deadline values are relative to the root clock.
    """
    if not isinstance(state, PublicSchedulingState):
        raise TypeError('Forecast generation requires a public decision state')
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)) or seed<0:
        raise ValueError('Scenario seed must be a nonnegative integer')
    draws = _predict(state, public_catalog(state), _nodes(int(seed), 2, 4))
    return _Scenarios(draws.count[1:], draws.product[1:], draws.arrival[1:], draws.due[1:])


def fast_paired_counts(state, choices, draws, *, width=4, depth=3, rows=None, audit=None,
                       cache=True, coalesce=True):
    """Run each chosen first action to termination under one public closed-loop policy.

    ``choices`` indexes ``state.raw_actions`` in caller order; its first entry
    anchors every paired margin. ``draws`` explicitly supplies ``count[S]`` and
    ``product,arrival,due[S,K]``; times are relative to ``state.now``. A zero-
    order row is an ordinary known-only scenario. ``rows`` optionally selects
    or reorders scenario rows. No random numbers are generated by this API.

    Results are integer [selected scenarios, chosen actions]. Counts include
    unresolved jobs with a final operation already in service at the root.
    A fulfilled order already recorded in ``state.completed`` contributes zero.
    Optional ``audit=(selected_scenario_position,chosen_action_position)``
    returns time, compact scenario order ID, machine for each legal decision.
    Wait has position (-1,-1). ``trace`` is empty when audit is omitted.

    ``work['simulator_steps']`` counts explicitly executed outer decisions;
    ``logical_steps`` includes the skipped suffix from same-world coalescence.
    ``beam_model_steps`` is the total number of simulated dispatches and legal
    waits inside the planner, including all greedy tails and forced prefixes.
    ``total_model_steps`` adds physically executed outer steps. Clock advances
    that the environment performs automatically are excluded from both counts.
    """
    start = perf_counter()
    if not isinstance(state, PublicSchedulingState):
        raise TypeError('The model accepts only PublicSchedulingState')
    if (not isinstance(width, int) or not isinstance(depth, int) or width<1 or depth<1):
        raise ValueError('Positive integer width and depth are required')
    choices = _indices(choices,len(state.raw_actions),'choices',distinct=True)
    worlds = _worlds(state,draws,rows)
    subset = replace(state,raw_actions=tuple(state.raw_actions[i] for i in choices))
    catalog = public_catalog(state)
    params, keep_alive = _prepare(subset, catalog, worlds)
    active = np.ascontiguousarray(np.flatnonzero((state.status==WAITING)|(state.status==IN_PROCESS)),dtype=np.int32)
    ready = np.full(len(state.status),state.now,dtype=np.float64)
    busy = state.machine_busy>=0
    ready[state.machine_busy[busy]] = state.machine_free[busy]
    absolute = [np.ascontiguousarray(state.instance.due_dates[active],dtype=np.float64),
                np.ascontiguousarray(ready[active]),np.ascontiguousarray(state.machine_free,dtype=np.float64)]
    params.known_due,params.known_ready,params.base_free = (v.ctypes.data for v in absolute)
    if audit is None:
        audit_s, audit_a = -1, -1
    else:
        if len(audit)!=2:
            raise ValueError('audit expects a selected scenario and selected root-action position')
        audit_s = int(_indices([audit[0]],len(worlds.count),'audit scenario')[0])
        audit_a = int(_indices([audit[1]],len(choices),'audit action')[0])
    cfg = state.cfg['action_space']
    horizon = int(state.cfg['episode']['max_decision_steps'])
    limit = 0 if audit is None else min(horizon,(2*params.stages+1)*(len(active)+int(worlds.count.max()))+params.machines+2)
    counts = np.empty((len(worlds.count),len(choices)),dtype=np.int32)
    trace = np.empty((limit,3),dtype=np.float64)
    work = np.empty(len(WORK_NAMES),dtype=np.int64)
    precomp = perf_counter()
    kernel = warm_native()
    entering = perf_counter()
    length = kernel(ctypes.byref(params),active.ctypes.data,len(state.status),state.now,float(state.instance.arrival_times.min()),
                    _price_for(state,catalog).takt,int(cfg['exposure']=='hopeful_first'),float(cfg['exposure_threshold']),
                    horizon,width,depth,int(cache),int(coalesce),audit_s,audit_a,counts.ctypes.data,work.ctypes.data,
                    trace.ctypes.data,limit)
    end = perf_counter()
    if length<0:
        issues = {-1:'a branch hit the official episode step cap',-2:'insufficient audit capacity',-3:'an illegal action was encountered'}
        raise RuntimeError(issues.get(length,f'unknown native error {length}'))
    stats = dict(zip(WORK_NAMES,map(int,work)))
    stats['beam_model_steps'] = stats['beam_model_dispatches']+stats['beam_model_waits']
    stats['total_model_steps'] = stats['simulator_steps']+stats['beam_model_steps']
    if stats['simulator_steps']+stats['saved_simulator_steps']!=stats['logical_steps']:
        raise RuntimeError('Native outer-step accounting mismatch')
    stats.update(seconds=end-start, prepare_seconds=precomp-start, build_load_seconds=entering-precomp,
                 kernel_seconds=end-entering)
    return ClosedBatch(counts,counts-counts[:,:1],stats,trace[:length].copy())
