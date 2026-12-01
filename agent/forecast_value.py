"""Public action values from feasible schedules of hypothetical arrival streams."""
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from agent.belief_beam import beam_outcomes, outcome_names
from agent.event_frontier import _price_for
from agent.paired_option_value import _nodes, _predict
from agent.predictive_demand import marginal_demand_value
from agent.recourse_features import _local_features, feature_names, public_catalog
from agent.recourse_scenarios import _Inputs, _Scenarios, _context
from environment.public import PublicSchedulingState


FEATURE_DIM = 52
PRIOR_INDEX = 28
DEFAULT_SEED = 312581
DEFAULT_ASSET = Path(__file__).resolve().parents[1] / 'configs/drl_rounds/assets/r10_forecast_train.npz'
FORECAST_NAMES = (*feature_names[:28], 'forecast_prior_margin', 'r5_prior_margin', 'known_beam_prior_margin',
    'forecast_response_margin', 'response_scramble_standard_error', 'response_first_scramble', 'response_second_scramble',
    'mean_feasible_count_margin', 'feasible_count_margin_sd', 'positive_count_share', 'negative_count_share',
    'count_change_from_no_arrival_margin', 'shallow_count_margin', 'mean_count_bound_gap_margin',
    'mean_shaped_bound_gap_margin', 'mean_search_gain_over_expert_margin', 'mean_priced_work_margin',
    'mean_priced_clearance_margin', 'no_arrival_best_count_margin', 'no_arrival_count_bound_gap_margin',
    'worst_count_margin', 'best_count_margin', 'absolute_count_margin_disagreement_with_shallow', 'r5_anchor')


@lru_cache(maxsize=1)
def _kernel():
    here = Path(__file__).resolve().parent
    source = here / 'forecast_value_kernel.cpp'
    beam = (here / 'belief_beam_kernel.cpp').read_text(encoding='utf-8')
    # Keep known-only search and every roster/beam rule identical. An idle
    # machine must also wake when a hypothetical stage-zero job arrives.
    hook = '        if (event == infinity) return false;'
    if beam.count(hook) != 1:
        raise RuntimeError('The shared beam clock changed; verify its hypothetical arrival hook')
    beam = beam.replace(hook, '        for (const auto& job : pos.jobs)\n'
                        '            if (job.stage < in.stages && job.ready > pos.now + eps) '
                        'event = std::min(event,job.ready);\n' + hook)
    digest = hashlib.sha256(source.read_bytes() + beam.encode() + (here/'recourse_kernel.cpp').read_bytes()).hexdigest()
    suffix = '.dll' if os.name == 'nt' else '.so'
    directory = here.parent / 'result/drl_epoch_pilot/build'
    target = directory / f'forecast_{digest[:20]}_{ctypes.sizeof(ctypes.c_void_p)*8}{suffix}'
    if not target.is_file():
        compiler = shutil.which('g++') or shutil.which('clang++')
        if compiler is None:
            raise RuntimeError('The forecast beam requires a C++17 compiler')
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as folder:
            temp = Path(folder)
            (temp/'beam_with_arrivals.hpp').write_text(beam, encoding='utf-8')
            out = temp / target.name
            flags = ['-static','-s'] if os.name=='nt' else ['-fPIC']
            process = subprocess.run([compiler, '-O3', '-std=c++17', '-shared', *flags, '-I', str(temp),
                                      '-I', str(here), str(source), '-o', str(out)], capture_output=True, text=True)
            if process.returncode:
                raise RuntimeError(f'Could not build forecast value kernel: {process.stderr}')
            if not target.is_file():
                try:
                    os.replace(out, target)
                except PermissionError:
                    if not target.is_file():
                        raise
    function = ctypes.CDLL(str(target)).forecast_beam
    function.argtypes = [ctypes.POINTER(_Inputs), ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    function.restype = None
    return function


def forecast_draws(state, seed=DEFAULT_SEED, *, groups=2):
    """Empty baseline followed by four public renewal draws per independent scramble."""
    if not isinstance(state, PublicSchedulingState):
        raise TypeError('Forecast draws require a public scheduling state')
    if not isinstance(seed,(int,np.integer)) or isinstance(seed,(bool,np.bool_)) or seed<0:
        raise ValueError('The public integration seed must be a nonnegative integer')
    if not isinstance(groups,int) or groups<1:
        raise ValueError('At least one independent scramble is required')
    return _predict(state, public_catalog(state), _nodes(int(seed),groups,4))


def _validated_draws(state, draws):
    n,p,a,d = (np.asarray(getattr(draws,k)) for k in ('count','product','arrival','due'))
    if (n.ndim!=1 or p.ndim!=2 or len(p)!=len(n) or p.shape!=a.shape or p.shape!=d.shape
            or not np.issubdtype(n.dtype,np.integer) or not np.issubdtype(p.dtype,np.integer)
            or np.any(n<0) or np.any(n>p.shape[1])):
        raise ValueError('Expected a count per scenario and aligned product, release and deadline arrays')
    valid = np.arange(p.shape[1])[None,:] < n[:,None]
    if (np.any(p[valid]<0) or np.any(p[valid]>=state.instance.product_count)
            or np.any(a[valid]<=0) or not np.isfinite(a[valid]).all() or not np.isfinite(d[valid]).all()):
        raise ValueError('Hypothetical jobs require a valid product, positive release and finite deadline')
    return _Scenarios(n,p,a,d)


def forecast_outcomes(state, draws, *, width=4, depth=3, catalog=None):
    """Return float64 [scenario, legal root, 20] in belief_beam.outcome_names order.

    Each index-4 count is attained by an enumerated/expert schedule on that
    hypothetical calendar. Index 5 is the internal optimistic count for its
    unexpanded subtrees. The two correspond to a sampled clairvoyant planning
    problem. Causal performance needs a separate online rollout.
    """
    if not isinstance(state, PublicSchedulingState):
        raise TypeError('Forecast outcomes require a public scheduling state')
    if not all(isinstance(v,(int,np.integer)) and not isinstance(v,(bool,np.bool_)) and v>=1 for v in (width,depth)):
        raise ValueError('Beam width and depth must be positive integers')
    draws = _validated_draws(state,draws)
    out = np.empty((len(draws.count),len(state.raw_actions),len(outcome_names)), dtype=np.float64)
    if not out.size:
        return out
    catalog = public_catalog(state) if catalog is None else catalog
    params, keep_alive, _ = _context(state,catalog,draws)
    price = _price_for(state,catalog)
    params.price, params.cost_tail = price.machine.ctypes.data, price.tail.ctypes.data
    rho = (len(state.status)+3)*price.takt/(state.now-state.instance.arrival_times.min()+4*price.takt)
    params.pressure = .8*rho/(1+rho)
    _kernel()(ctypes.byref(params),int(width),int(depth),out.ctypes.data)
    return out


def forecast_priors(state, catalog=None, *, demand_weight=.6):
    """Return the original centered known-order W12D4 score and R5 entry score."""
    if not isinstance(state,PublicSchedulingState):
        raise TypeError('Forecast priors require a public scheduling state')
    if not state.raw_actions:
        return np.empty(0,np.float32),np.empty(0,np.float32)
    catalog = public_catalog(state) if catalog is None else catalog
    known = beam_outcomes(state,catalog)[:,0]
    known = (known-known.mean()).astype(np.float32)
    change,se = marginal_demand_value(state)
    supported = np.sign(change)*np.maximum(np.abs(change)-se,0.)
    base = known.copy()
    base += demand_weight*(supported-supported.mean())
    return known,base


def frame_from_outcomes(state, r5, known, bundle, *, catalog=None):
    """Build the 52 columns from one empty and two four-draw blocks, in that order."""
    if not isinstance(state,PublicSchedulingState):
        raise TypeError('A public frame needs a public scheduling state')
    n = len(state.raw_actions)
    r5,known,bundle = np.asarray(r5),np.asarray(known),np.asarray(bundle)
    if r5.shape!=(n,) or known.shape!=(n,) or bundle.shape!=(9,n,len(outcome_names)):
        raise ValueError('Expected aligned R5/known scores and nine forecast rows')
    x = np.zeros((n,FEATURE_DIM),np.float32)
    if not n:
        return x
    x[:,:28] = _local_features(state,public_catalog(state) if catalog is None else catalog)[:,:28]
    anchor = int(r5.argmax())
    def relative(values):
        return values-values[anchor]
    count = bundle[1:,:,4]
    base_count = bundle[0,:,4]
    effects = bundle[1:,:,0]-bundle[:1,:,0]
    effects = effects-effects[:,anchor,None]
    groups = effects.reshape(2,4,n).mean(axis=1)
    mean = groups.mean(axis=0)
    se = np.abs(groups[0]-groups[1])/2
    supported = np.sign(mean)*np.maximum(np.abs(mean)-se,0.)
    prior = .55*relative(r5)+.45*(relative(known)+.85*supported)
    c = count-count[:,anchor,None]
    from_known = c-relative(base_count)
    shallow = bundle[1:,:,6]-bundle[1:,anchor,None,6]
    count_gap = bundle[1:,:,5]-count
    shaped_gap = bundle[1:,:,3]-bundle[1:,:,2]
    expert_gain = bundle[1:,:,2]-bundle[1:,:,18]
    x[:,28:] = np.column_stack((prior,relative(r5),relative(known),mean,se,groups[0],groups[1],
        c.mean(0),np.sqrt(np.mean((c-c.mean(0))**2,axis=0)),(c>0).mean(0),(c<0).mean(0),
        from_known.mean(0),shallow.mean(0),relative(count_gap.mean(0)),relative(shaped_gap.mean(0)),
        relative(expert_gain.mean(0)),relative(bundle[1:,:,7].mean(0)),relative(bundle[1:,:,8].mean(0)),
        relative(base_count),relative(bundle[0,:,5]-base_count),c.min(0),c.max(0),
        np.abs(c-shallow).mean(0),np.arange(n)==anchor))
    return x


def forecast_diagnostics(state, spec=None):
    """Return the frame and beam work, counting child nodes rather than environment steps."""
    if not isinstance(state,PublicSchedulingState):
        raise TypeError('A forecast frame requires a public scheduling state')
    n = len(state.raw_actions)
    spec = {} if spec is None else spec
    seed = spec.get('query_seed',DEFAULT_SEED)
    width = spec.get('forecast_width',4)
    depth = spec.get('forecast_depth',3)
    stats = dict(seed=seed,width=width,depth=depth,anchor=None,synthetic_worlds=0,
                 expanded_children=0,expert_completions=0,forced_starts=0)
    if n<=1:
        x = np.zeros((n,FEATURE_DIM),np.float32)
        if n:
            x[:,:28] = _local_features(state,public_catalog(state))[:,:28]
            x[0,51] = 1.
            stats['anchor']=0
        return x,stats
    cat = public_catalog(state)
    known,r5 = forecast_priors(state,cat,demand_weight=spec.get('demand_weight',.6))
    draws = forecast_draws(state,seed)
    out = forecast_outcomes(state,draws,width=width,depth=depth,catalog=cat)
    x = frame_from_outcomes(state,r5,known,out,catalog=cat)
    stats.update(anchor=int(r5.argmax()),synthetic_worlds=8,expanded_children=int(out[:,:,10].sum()),
                 expert_completions=int(out[:,:,16].sum()),forced_starts=int(out[:,:,11].sum()))
    return x,stats


def forecast_frame(state, spec=None):
    """Public float32 [len(state.raw_actions), 52], preserving the declared action order."""
    return forecast_diagnostics(state,spec)[0]


@dataclass(frozen=True)
class ForecastView:
    frame: np.ndarray
    positions: np.ndarray
    causal: np.ndarray
    hindsight: np.ndarray
    group: int
    state_index: int
    input_half: int


def input_query_rows(frame):
    """Rows the source collector would query for every winner of the other half.

    Each orientation is a fresh input. The collector originally proposed the
    two orientation-specific winners, the known-only winner and three R5 rows,
    capped its deterministic pool at five, then filled to four when possible.
    A menu of at most four is fully labeled. On larger menus, intersecting the
    deterministic proposals over *all* possible other winners removes the
    target-dependent inclusion event. The output order also uses just the input.
    """
    x = np.asarray(frame)
    if x.ndim!=2 or x.shape[1]!=FEATURE_DIM or np.count_nonzero(x[:,51]==1)!=1:
        raise ValueError('Expected a nonempty forecast frame with one R5 anchor')
    n = len(x)
    anchor = int(x[:,51].argmax())
    winner = int(x[:,28].argmax())
    known = int(x[:,30].argmax())
    ranking = np.argsort(-x[:,29],kind='stable').tolist()
    guaranteed = set(range(n))
    if n>4:
        for other in range(n):
            pool = list(dict.fromkeys((anchor,winner,other,known,*ranking[:3])))[:5]
            guaranteed.intersection_update(pool)
    order = dict.fromkeys((anchor,winner,known,*ranking))
    return np.array([j for j in order if j in guaranteed],dtype=np.int32)


def forecast_views(path=None, *, reverse=True, selection='input_only'):
    """Yield training-only views with complete signed counts from the opposite eight draws.

    Positions index the action rows of the frame, with the R5 anchor first.
    Both directions share the same anonymous shop and snapshot index. Default
    proposals are fully determined by the input half. The explicitly selected
    'recorded' variant reproduces the original joint proposal sampling.
    """
    if selection not in ('input_only','recorded'):
        raise ValueError('Use input_only or recorded proposal selection')
    with np.load(DEFAULT_ASSET if path is None else path,allow_pickle=False) as data:
        frames,offsets,query_offsets = data['frames'],data['offsets'],data['query_offsets']
        positions,groups=data['positions'],data['group']
        causal,hindsight=data['causal'],data['hindsight']
    for i,group in enumerate(groups):
        lo,hi = offsets[i:i+2]
        q,r = query_offsets[i:i+2]
        for half in range(2 if reverse else 1):
            x = frames[half,lo:hi]
            raw = positions[q:r]
            if selection=='recorded':
                ids,s = raw,slice(None)
            else:
                ids = input_query_rows(x)
                index = {int(row):j for j,row in enumerate(raw)}
                s = [index[int(row)] for row in ids]
            yield ForecastView(x,ids,causal[1-half,q:r][s],hindsight[1-half,q:r][s],
                               int(group),i,half)
