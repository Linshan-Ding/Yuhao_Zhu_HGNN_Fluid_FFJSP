"""Physical-kernel bindings for the six-offer policy, including deterministic work counts."""
import ctypes
from dataclasses import replace
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from agent import belief_beam
from agent.event_frontier import _price_for
from agent.recourse_scenarios import _Inputs, _Scenarios, _context


HERE = Path(__file__).resolve().parent
ENGINE = Path(belief_beam.__file__).resolve().parent
POINTER = ctypes.c_void_p
INTEGER = ctypes.c_int
DOUBLE = ctypes.c_double


def _replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError('The shared beam transition changed. Revalidate the six-offer kernel.')
    return source.replace(old, new)


@lru_cache(maxsize=2)
def _kernel(mode):
    beam = (ENGINE / 'belief_beam_kernel.cpp').read_text(encoding='utf8')
    step = 'bool step(const Inputs& in, Position& pos, Action action) {'
    if mode == 'prefix':
        source = HERE / 'causal_six_prefix.cpp'
        header = 'future_beam.hpp'
        beam = _replace_once(beam, step, step + '\n    if(action.order>=0)++meter::dispatches; else if(action.order==-1)++meter::waits; else ++meter::advances;')
        clock = '        if (event == infinity) return false;'
        beam = _replace_once(beam, clock, '        for(const auto& j:pos.jobs) if(j.stage<in.stages && j.ready>pos.now+eps) event=std::min(event,j.ready);\n' + clock)
        root = '    step(in, after, {in.first_order[a], in.first_machine[a]});'
        beam = _replace_once(beam, root, '    if(a>=0) ' + root.strip())
        beam = '#include <cstdint>\nnamespace meter { thread_local std::int64_t dispatches=0,waits=0,advances=0; }\n' + beam
        symbol = 'prefix_forecast'
        args, status = [ctypes.POINTER(_Inputs), POINTER, POINTER], None
    else:
        source = HERE / 'causal_six_kernel.cpp'
        header = 'closed_instrumented_beam.hpp'
        beam = _replace_once(beam, step, step + '\n    if(action.order>=0)++closed_return_meter::dispatches; else if(action.order==-1)++closed_return_meter::waits;')
        beam = '#include <cstdint>\nnamespace closed_return_meter { thread_local std::int64_t dispatches=0,waits=0; }\n' + beam
        symbol = 'coupled_differences'
        args = [ctypes.POINTER(_Inputs), POINTER, INTEGER, DOUBLE, DOUBLE, DOUBLE, INTEGER,
                DOUBLE, INTEGER, INTEGER, INTEGER, POINTER, POINTER]
        status = INTEGER
    fingerprint = hashlib.sha256(source.read_bytes() + beam.encode() + (ENGINE / 'recourse_kernel.cpp').read_bytes())
    if mode == 'closed':
        fingerprint.update((ENGINE / 'closed_return_kernel.cpp').read_bytes())
    cache = HERE / '__pycache__' / 'causal_six'
    extension = '.dll' if os.name == 'nt' else '.so'
    name = f'{mode}_{fingerprint.hexdigest()[:20]}_{ctypes.sizeof(POINTER)*8}{extension}'
    target = cache / name
    if not target.is_file():
        compiler = shutil.which('g++') or shutil.which('clang++')
        if compiler is None:
            raise RuntimeError('Building the six-offer planner requires a C++17 compiler')
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            directory = Path(tmp)
            (directory / header).write_text(beam, encoding='utf8')
            product = directory / name
            flags = ['-static', '-s'] if os.name == 'nt' else ['-fPIC']
            run = subprocess.run([compiler, '-O3', '-std=c++17', '-shared', *flags,
                                  '-I', str(directory), '-I', str(ENGINE), str(source),
                                  '-o', str(product)], capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(f'Could not build {mode} planner: {run.stderr}')
            if not target.is_file():
                try:
                    os.replace(product, target)
                except PermissionError:
                    if not target.is_file():
                        raise
    function = getattr(ctypes.CDLL(str(target)), symbol)
    function.argtypes, function.restype = args, status
    return function


def prefix_outcomes(state, catalog, draws):
    prices = _price_for(state, catalog)
    params, buffers, _ = _context(state, catalog, draws)
    params.price, params.cost_tail = prices.machine.ctypes.data, prices.tail.ctypes.data
    rho = (len(state.status) + 3) * prices.takt / (state.now - state.instance.arrival_times.min() + 4 * prices.takt)
    params.pressure = .8 * rho / (1 + rho)
    values = np.empty((len(draws.count), len(state.raw_actions), len(belief_beam.outcome_names)))
    work = np.zeros(5, np.int64)
    _kernel('prefix')(ctypes.byref(params), values.ctypes.data, work.ctypes.data)
    return values, int(work[0] + work[1])


def closed_margins(state, catalog, rows, draws):
    """Return [8, queried rows] exact integer differences with respect to rows[0]."""
    used = np.arange(draws.product.shape[1])[None, :] < draws.count[:, None]
    if np.any(state.now + draws.arrival[used] <= state.now + 1e-9):
        raise ValueError('Synthetic releases must occur after the root event tolerance')
    absolute = _Scenarios(draws.count, draws.product, state.now + draws.arrival, state.now + draws.due)
    prices = _price_for(state, catalog)
    query = replace(state, raw_actions=tuple(state.raw_actions[i] for i in rows))
    params, buffers, active = _context(query, catalog, absolute)
    params.price, params.cost_tail = prices.machine.ctypes.data, prices.tail.ctypes.data
    rate = (len(state.status) + 3.) / (state.now - state.instance.arrival_times.min() + 4. * prices.takt)
    rho = rate * prices.takt
    params.pressure = .8 * rho / (1. + rho)
    active = np.ascontiguousarray(active, dtype=np.int32)
    clocks = np.full(len(state.status), state.now, dtype=float)
    running = state.machine_busy >= 0
    clocks[state.machine_busy[running]] = state.machine_free[running]
    due, ready, free = (np.ascontiguousarray(v, dtype=np.float64) for v in
                        (state.instance.due_dates[active], clocks[active], state.machine_free))
    params.known_due, params.known_ready, params.base_free = due.ctypes.data, ready.ctypes.data, free.ctypes.data
    limit = int(state.cfg['episode']['max_decision_steps'])
    if (2 * params.stages + 1) * (len(active) + int(draws.count.max())) + params.machines + 2 >= limit:
        raise ValueError('Physical joins require a nonbinding episode decision cap')
    out = np.empty((len(draws.count), len(rows)), np.int32)
    work = ctypes.c_int64()
    space = state.cfg['action_space']
    ret = _kernel('closed')(ctypes.byref(params), active.ctypes.data, len(state.status), state.now,
                            float(state.instance.arrival_times.min()), prices.takt,
                            int(space['exposure'] == 'hopeful_first'), float(space['exposure_threshold']),
                            limit, 4, 3, out.ctypes.data, ctypes.byref(work))
    if ret:
        raise RuntimeError(f'Invalid six-offer closed simulation status {ret}')
    return out, int(work.value)
