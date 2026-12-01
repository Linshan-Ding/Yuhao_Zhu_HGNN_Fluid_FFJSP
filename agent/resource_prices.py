"""Executable reservations at different marginal prices for visible and forecast machine capacity."""
import ctypes
from functools import lru_cache

import numpy as np

from agent import belief_beam,recourse_scenarios
from agent.event_frontier import _price_for
from agent.predictive_demand import demand_draws
from agent.recourse_features import public_catalog
from environment.env import IN_PROCESS,WAITING


MODES=("catalog","low","high","smooth","uniform","queue","deadline","queue_high")


@lru_cache(32)
def static_terms(shape,stages,blob):
    table=np.frombuffer(blob,np.float64).reshape(shape)
    values=table.reshape(-1,stages,shape[1])
    fast=np.where(values>0,values,np.inf).min(2)
    routing=np.where(values>0,fast[:,:,None]/np.maximum(values,1e-8),0.)**3
    routing/=routing.sum(2,keepdims=True)
    service=routing*values
    return service,1./fast.sum(1).mean()


def public_prices(state):
    cat=public_catalog(state)
    standard=_price_for(state,cat)
    stages=state.instance.stage_count
    service,unit=static_terms(cat.durations.shape,stages,cat.durations.tobytes())
    active=np.flatnonzero((state.status==WAITING)|(state.status==IN_PROCESS))
    products=state.instance.order_product
    mixture=np.bincount(products,minlength=state.instance.product_count)+4.
    mixture/=mixture.sum()
    future=(mixture[:,None,None]*service).sum((0,1))
    phase=state.stage[active]+(state.status[active]==IN_PROCESS)
    remain=cat.remaining[products[active],phase]
    window=state.instance.due_dates[active]-state.now
    slack=(window-remain)/max(state.t_ref,1.)
    urgency=1/(1+np.exp(np.clip(4.*(slack-.35),-20,20)))
    exposure=(np.arange(stages)[None,:]>=phase[:,None])
    demand=service[products[active]]*exposure[:,:,None]
    remaining=np.maximum(state.machine_free-state.now,0.)
    horizon=max(state.t_ref,1.)
    queue=(demand.sum((0,1))+remaining)/horizon
    tight=((demand*urgency[:,None,None]).sum((0,1))+remaining)/horizon
    distributed=recourse_scenarios._prices(cat.durations.shape,tuple(state.instance.machines_per_stage),
                                          cat.durations.tobytes())[1]
    machine_inputs=np.stack((standard.machine/unit,distributed/unit,cat.price,future/standard.takt,queue,tight,
        remaining/horizon,np.full(len(queue),len(active)/max(1,state.instance.machine_count)),
        np.full(len(queue),slack.mean()),np.full(len(queue),np.mean(urgency))),axis=-1).astype(np.float32)
    def dynamic(backlog):
        w=(.22+.48*future/max(future.mean(),1e-10)+.30*standard.machine/unit)
        w*=.65+.7*backlog/(1+backlog)
        return np.ascontiguousarray(unit*w/max(float(np.mean(w)),1e-10))
    prices=(standard.machine,standard.machine,standard.machine,distributed,
            np.full(len(queue),unit),dynamic(queue),dynamic(tight),dynamic(queue))
    return cat,standard,machine_inputs,prices


def paired_menu(state, modes=MODES, *, width=6,depth=3):
    """Return [action, price profile] objective values from identical legal event continuation families."""
    cat,standard,machine,prices=public_prices(state)
    draws=demand_draws(state,cat)
    base,base_buffers,_=recourse_scenarios._context(state,cat,belief_beam._EMPTY)
    forecast,forecast_buffers,_=recourse_scenarios._context(state,cat,draws)
    n=len(state.raw_actions)
    rho=(len(state.status)+3.)*standard.takt/(state.now-state.instance.arrival_times.min()+4.*standard.takt)
    pressure=.8*rho/(1+rho)
    scores=[]
    native=0
    cap=2*(forecast.known+forecast.future_limit)*forecast.stages+forecast.machines+8
    scratch=np.empty((cap,3),np.float64)
    beam=np.empty((n,len(belief_beam.outcome_names)))
    out=np.empty((forecast.draws,n,3,6),np.float64)
    for mode in modes:
        idx=MODES.index(mode)
        price=np.ascontiguousarray(prices[idx],dtype=np.float64)
        table=np.where(cat.durations>0,cat.durations*price,np.inf).min(1).reshape(-1,state.instance.stage_count)
        tail=np.ascontiguousarray(np.column_stack((np.cumsum(table[:,::-1],axis=1)[:,::-1],np.zeros(len(table)))))
        factor={"low":.42,"high":2.15,"queue_high":2.15}.get(mode,1.)
        for inputs in (base,forecast):
            inputs.pressure=factor*pressure
            inputs.price=price.ctypes.data
            inputs.cost_tail=tail.ctypes.data
        belief_beam._kernel()(ctypes.byref(base),width,depth,beam.ctypes.data)
        if recourse_scenarios._kernel()(ctypes.byref(forecast),out.ctypes.data,-1,-1,-1,scratch.ctypes.data,cap)<0:
            raise ValueError("Invalid public marginal-capacity continuation")
        native+=int(beam[:,10].sum())
        anchor=out[0,:,:,1]
        marginal=out[1:,:,:,1]-anchor
        order=np.argsort(.5*(anchor+out[1:,:,:,1].mean(0)),axis=1)
        ix=np.arange(n)
        effects=.75*marginal[:,ix,order[:,-1]]+.25*marginal[:,ix,order[:,1]]
        effects-=effects.mean(1,keepdims=True)
        mean=effects.mean(0)
        supported=np.sign(mean)*np.maximum(np.abs(mean)-effects.std(0)/np.sqrt(len(effects)),0.)
        value=beam[:,0]+.6*supported
        scores.append((value-value.max()).astype(np.float32))
    return np.column_stack(scores),machine,native
