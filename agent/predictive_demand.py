"""Public, paired estimates of the incremental value of an unknown order stream."""
from functools import lru_cache
import numpy as np

from agent.recourse_features import public_catalog
from agent.recourse_scenarios import _Scenarios, scenario_outcomes


@lru_cache(maxsize=1)
def demand_shocks():
    from scipy.stats import qmc
    # Common integration nodes for every candidate. None of the simulator's
    # training or test random numbers are used to generate these nodes.
    return qmc.Sobol(d=18,scramble=True,seed=7193).random_base2(5).reshape(32,6,3)


def demand_draws(state,catalog):
    public=state.instance
    seen=public.order_product
    age=state.now-float(public.arrival_times.min())
    gap=(age+6*catalog.takt)/(len(seen)+5)
    mix=(np.bincount(seen,minlength=public.product_count)+6)/(len(seen)+6*public.product_count)
    ratios=np.sort((public.due_dates-public.arrival_times)/catalog.remaining[seen,0])
    shocks=demand_shocks()
    gaps=-gap*np.log1p(-shocks[:,:,0])
    times=gaps.cumsum(1)
    horizon=min(4.5*gap,max(1.8*gap,1.4*float(state.t_ref)))
    sizes=(times<=horizon).sum(1)
    products=np.searchsorted(np.cumsum(mix),shocks[:,:,1],side='right').clip(0,public.product_count-1)
    slack=ratios[np.minimum((shocks[:,:,2]*len(ratios)).astype(int),len(ratios)-1)]*catalog.remaining[products,0]
    empty=np.zeros((1,times.shape[1]))
    return _Scenarios(np.r_[0,sizes].astype(np.int32),np.vstack([empty,products]).astype(np.int32),
                      np.vstack([empty,times]),np.vstack([empty,times+slack]))


def marginal_demand_value(state):
    """Additional return over the same no-arrival rollout, evaluated before revelation."""
    catalog=public_catalog(state);draws=demand_draws(state,catalog)
    result,_=scenario_outcomes(state,catalog,draws)
    base=result[0,:,:,1]
    mean=result[1:,:,:,1].mean(0)
    order=np.argsort(.5*(base+mean),axis=1)
    a=np.arange(len(base))
    # One continuation mixture per action is used on every arrival draw.
    difference=result[1:,:,:,1]-base
    marginal=.75*difference[:,a,order[:,-1]]+.25*difference[:,a,order[:,1]]
    advantage=marginal-marginal.mean(1,keepdims=True)
    return advantage.mean(0),advantage.std(0)/np.sqrt(len(advantage))
