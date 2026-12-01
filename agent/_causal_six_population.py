"""Frozen finite-shop prior and eight shared, arrived-history-conditioned continuations."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc

from agent.event_frontier import _price_for
from agent.recourse_features import public_catalog
from agent.recourse_scenarios import _Scenarios
from environment.public import PublicSchedulingState


ASSET = Path(__file__).resolve().parents[1] / 'configs/drl_rounds/assets/causal_six_population.npz'


@lru_cache(maxsize=1)
def model():
    with np.load(ASSET,allow_pickle=False) as f:return {k:f[k] for k in f.files}


@dataclass
class Belief:
    takt:float
    stop:float
    rate:np.ndarray
    probability:np.ndarray
    caps:np.ndarray
    mix:np.ndarray
    allowance_quantiles:np.ndarray
    route:np.ndarray
    old_gap:float
    allowance_scale:float


def belief(st):
    if not isinstance(st,PublicSchedulingState):raise TypeError('Only an arrived-order snapshot is accepted')
    m=model();cat=public_catalog(st);takt=_price_for(st,cat).takt
    obs=st.instance;seen=obs.order_product;n=len(seen)
    last=obs.arrival_times.max();first=obs.arrival_times.min()
    rate=m['rate'];age=(last-first)/takt;silence=(st.now-last)/takt
    at_last=np.log(m['rate_prior'])+(n-1)*np.log(rate)-age*rate;at_last-=logsumexp(at_last)
    still=at_last-silence*rate;log_survive=logsumexp(still);pr=np.exp(still-log_survive)
    prior=m['size'];mean=float(m['average_size'])
    if n+7<len(prior):
        rem=np.r_[prior[n:n+6],prior[n+6:].sum()];rem/=rem.sum()
    else:
        h=1/mean;rem=np.r_[h*(1-h)**np.arange(6),(1-h)**6]
    p_end=rem[0]/(rem[0]+(1-rem[0])*np.exp(log_survive))
    live=rem[1:]/rem[1:].sum()
    cap=np.r_[p_end,(1-p_end)*live]
    global_mix=(m['product'] if len(m['product'])==obs.product_count else
                np.full(obs.product_count,1./obs.product_count))
    prod=np.bincount(seen,minlength=obs.product_count)+m['concentration']*global_mix
    prod/=prod.sum()
    ratio=(obs.due_dates-obs.arrival_times)/cat.remaining[seen,0]
    # The allowance scale of a shop is uncertain, particularly after one
    # order. Integrate over all scales compatible with the observed extremes.
    half=max(float(m['half_width']),(ratio.max()-ratio.min())/(ratio.max()+ratio.min())+1e-5)
    lower=ratio.max()/(1+half);upper=ratio.min()/(1-half)
    mids=lower+(np.arange(32)+.5)/32*(upper-lower)
    logw=np.log(np.interp(mids,m['grid'],m['density']))-n*np.log(mids)
    w=np.exp(logw-logsumexp(logw))
    allowance=np.linspace(mids.min()*(1-half),mids.max()*(1+half),129)
    cdf=np.clip((allowance[:,None]-mids*(1-half))/(2*half*mids),0,1)@w
    q=np.interp(np.linspace(0.,1.,129),cdf,allowance)
    gap=(st.now-first+6*cat.takt)/(n+5)
    return Belief(takt,float(p_end),rate,pr,cap,prod,q,cat.remaining[:,0],float(gap),float(w@mids))


@lru_cache(maxsize=8)
def extra_nodes(seed,groups,nodes):
    size=int(nodes).bit_length()-1
    return np.concatenate([qmc.Sobol(2,scramble=True,seed=seed+2343919+z).random_base2(size)
                           for z in range(groups)])


def future_draws(st,b,points,seed,groups,nodes):
    extra=extra_nodes(seed,groups,nodes)
    if len(points)!=len(extra):raise ValueError('The shared integration rows differ')
    rate=b.rate[np.searchsorted(np.cumsum(b.probability),extra[:,0]).clip(0,len(b.rate)-1)]
    cap=np.searchsorted(np.cumsum(b.caps),extra[:,1]).clip(0,6)
    times=(-b.takt/rate[:,None]*np.log1p(-points[:,:,0])).cumsum(1)
    # Identical horizon and maximum of six offers as the legacy physical
    # search, so improved model quality does not buy a longer forecast.
    horizon=min(4.5*b.old_gap,max(1.8*b.old_gap,1.4*float(st.t_ref)))
    count=np.minimum((times<=horizon).sum(1),cap)
    p=np.searchsorted(np.cumsum(b.mix),points[:,:,1],side='right').clip(0,len(b.mix)-1)
    a=np.interp(points[:,:,2],np.linspace(0,1,len(b.allowance_quantiles)),b.allowance_quantiles)
    blanks=np.zeros((1,points.shape[1]))
    return _Scenarios(np.r_[0,count].astype(np.int32),np.vstack((blanks,p)).astype(np.int32),
                      np.vstack((blanks,times)),np.vstack((blanks,times+a*b.route[p])))



@lru_cache(maxsize=8)
def _points(seed, width):
    dimension = 3+3*width
    return np.concatenate([qmc.Sobol(dimension,scramble=True,seed=seed+i).random_base2(2) for i in range(2)])


def closed_worlds(st, b, seed=312581):
    """Draw the first six in-window releases of each fitted finite stream.

    Sobol dimension stays identical to the complete-stream construction so every
    retained coordinate matches the frozen teacher, including after long histories.
    """
    if not isinstance(st,PublicSchedulingState):
        raise TypeError('Stream prediction needs an arrived-only public state')
    m=model();n=len(st.status)
    width=len(m['size'])
    u=_points(seed,width)
    positive=m['size'][n+1:].copy()
    if len(positive)==0 or not positive.sum():
        h=1/float(m['average_size'])
        positive=(1-h)**np.arange(width)*h
        positive[-1]+=(1-h)**width
    positive/=positive.sum()
    upper=np.minimum((u[:,1]-b.stop)/max(1-b.stop,1e-15),1-1e-15)
    lengths=np.where(u[:,1]<b.stop,0,1+np.searchsorted(np.cumsum(positive),upper))
    lengths=lengths.clip(0,width).astype(np.int32)
    k=min(6,max(int(lengths.max()),1))
    marked=u[:,3:3+3*k].reshape(len(u),k,3)
    rate=b.rate[np.searchsorted(np.cumsum(b.probability),u[:,0]).clip(0,len(b.rate)-1)]
    arrival=(-b.takt/rate[:,None]*np.log1p(-marked[:,:,0])).cumsum(1)
    product=np.searchsorted(np.cumsum(b.mix),marked[:,:,1]).clip(0,len(b.mix)-1).astype(np.int32)
    ratio=(st.instance.due_dates-st.instance.arrival_times)/b.route[st.instance.order_product]
    half=max(float(m['half_width']),(ratio.max()-ratio.min())/(ratio.max()+ratio.min())+1e-5)
    lo=ratio.max()/(1+half);hi=ratio.min()/(1-half)
    mids=lo+(np.arange(32)+.5)/32*(hi-lo)
    logw=np.log(np.interp(mids,m['grid'],m['density']))-n*np.log(mids)
    w=np.exp(logw-logsumexp(logw))
    # One common latent promised-delivery scale per hypothetical shop; only
    # order-specific jitter is resampled for each newly revealed order.
    mu=mids[np.searchsorted(np.cumsum(w),u[:,2]).clip(0,len(mids)-1)]
    due=arrival+mu[:,None]*(1-half+2*half*marked[:,:,2])*b.route[product]
    horizon=min(4.5*b.old_gap,max(1.8*b.old_gap,1.4*float(st.t_ref)))
    counts=np.minimum(lengths,(arrival<=horizon).sum(1)).astype(np.int32)
    return _Scenarios(counts,product,arrival,due)
