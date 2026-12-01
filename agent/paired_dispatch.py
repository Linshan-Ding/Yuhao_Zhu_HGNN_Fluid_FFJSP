"""Distributional dispatch actor with paired terminal returns from public posterior simulations."""
from functools import lru_cache

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import qmc
from torch import nn

from agent._causal_six_native import closed_margins
from agent._causal_six_population import belief, model as population_prior
from agent.belief_beam import beam_outcomes
from agent.experience_graph import ExperienceGraphActor, pack
from agent.price_actor import price_frame
from agent.recourse_features import public_catalog
from agent.recourse_scenarios import _Scenarios
from environment.interfaces import Dispatch, Wait
from environment.public import PublicSchedulingState


@lru_cache(8)
def integration_nodes(seed, offers):
    return np.concatenate([qmc.Sobol(3+3*offers,scramble=True,seed=seed+i).random_base2(3)
                           for i in range(2)])


def posterior_worlds(state, posterior, spec):
    """Stratify a shared finite renewal stream, keeping one latent deadline scale per shop."""
    if not isinstance(state,PublicSchedulingState):
        raise TypeError("Posterior prediction requires arrived-order observations")
    prior = population_prior()
    n = len(state.status)
    offers = spec["forecast_offers"]
    u = integration_nodes(spec["integration_seed"],offers)
    live_sizes = prior["size"][n+1:].copy()
    if not len(live_sizes) or live_sizes.sum()==0:
        hazard = 1/float(prior["average_size"])
        live_sizes = hazard*(1-hazard)**np.arange(offers)
        live_sizes[-1] += (1-hazard)**offers
    live_sizes /= live_sizes.sum()
    q = np.clip((u[:,1]-posterior.stop)/max(1-posterior.stop,1e-15),0,1-1e-15)
    lengths = np.where(u[:,1]<posterior.stop,0,1+np.searchsorted(live_sizes.cumsum(),q))
    marks = u[:,3:].reshape(len(u),offers,3)
    rate = posterior.rate[np.searchsorted(posterior.probability.cumsum(),u[:,0]).clip(0,len(posterior.rate)-1)]
    arrivals = (-posterior.takt/rate[:,None]*np.log1p(-marks[:,:,0])).cumsum(1)
    product = np.searchsorted(posterior.mix.cumsum(),marks[:,:,1]).clip(0,len(posterior.mix)-1).astype(np.int32)
    observed = state.instance
    ratios = (observed.due_dates-observed.arrival_times)/posterior.route[observed.order_product]
    half = max(float(prior["half_width"]),(ratios.max()-ratios.min())/(ratios.max()+ratios.min())+1e-5)
    low,high = ratios.max()/(1+half),ratios.min()/(1-half)
    scales = low+(np.arange(32)+.5)/32*(high-low)
    log_weights = np.log(np.interp(scales,prior["grid"],prior["density"]))-n*np.log(scales)
    probability = np.exp(log_weights-logsumexp(log_weights))
    mu = scales[np.searchsorted(probability.cumsum(),u[:,2]).clip(0,len(scales)-1)]
    due = arrivals+mu[:,None]*(1-half+2*half*marks[:,:,2])*posterior.route[product]
    horizon = min(spec["max_arrival_gaps"]*posterior.old_gap,
                  max(3*posterior.old_gap,spec["lookahead_service_times"]*state.t_ref))
    counts = np.minimum(lengths,(arrivals<=horizon).sum(1)).astype(np.int32)
    return _Scenarios(counts,product,arrivals,due)


def base_frame(source):
    """The training corpus supplies five price profiles and the public reference, but no new simulations."""
    frame = np.zeros_like(source)
    frame[:,:33] = source[:,:33]
    frame[:,33] = source[:,36]
    frame[int(source[:,36].argmax()),36] = 1.
    return frame


def evidence_frame(state,spec):
    source,nodes,work = price_frame(state)
    frame = base_frame(source)
    if spec.get("policy")=="no_posterior":
        return frame,nodes+work
    anchor = int(frame[:,36].argmax())
    cat = public_catalog(state)
    known = beam_outcomes(state,cat,width=spec["known_width"],depth=spec["known_depth"])
    # Include the reference and distinct first choices of physically different continuations.
    # The root action remains unconstrained in PPO. Missing terminal estimates receive no credit.
    profiles = [known[:,4],known[:,0],source[:,28:36].mean(1),source[:,36]]
    ranks = [np.lexsort((np.arange(len(x)),-source[:,36],-x)) for x in profiles]
    rows = [anchor]
    for choices in zip(*ranks,strict=True):
        for a in choices:
            if int(a) not in rows:
                rows.append(int(a))
            if len(rows)>=min(spec["queried_actions"],len(frame)):
                break
        if len(rows)>=min(spec["queried_actions"],len(frame)):
            break
    if len(rows)>1:
        worlds = posterior_worlds(state,belief(state),spec)
        margins,expanded = closed_margins(state,cat,np.asarray(rows),worlds)
        halves = margins.reshape(2,8,len(rows)).mean(1)
        frame[rows,34] = halves.mean(0)
        frame[rows,35] = halves.mean(0) if spec.get("policy")=="mean_return" else halves.min(0)
        work += expanded
    return frame,nodes+int(known[:,10].sum())+work


class PairedDispatchActor(ExperienceGraphActor):
    """PPO learns state-dependent confidence and action preferences within each observed candidate set."""
    def __init__(self,spec):
        super().__init__(dict(spec,prior_scale=0.))
        width = spec["width"]
        self.precision = nn.Sequential(nn.Linear(2*width,width//2),nn.SiLU(),nn.Linear(width//2,2))
        nn.init.zeros_(self.precision[-1].weight)
        nn.init.zeros_(self.precision[-1].bias)

    def outputs(self,x,mask):
        h = self.encoder(x.clamp(-10.,10.))
        mean = (h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
        maximum = h.masked_fill(~mask[:,:,None],-1e9).amax(1)
        context = torch.cat((mean,maximum),dim=-1)
        attended,_ = self.attention(h,h,h,key_padding_mask=~mask,need_weights=False)
        z = self.transition(torch.cat((h,attended,h-mean[:,None]),dim=-1))
        atoms = self.advantage(z)
        relative = self.preferences(z).squeeze(-1)+(atoms.softmax(-1)*self.atoms).sum(-1)
        anchor = x[:,:,36]
        delta = (relative-(anchor*relative).sum(1,keepdim=True)).tanh()
        confidence,discount = self.precision(context).sigmoid().unbind(1)
        # Amounts are expected extra whole orders from choosing the action at this epoch.
        gain = x[:,:,34]-(.15+.55*discount[:,None])*(x[:,:,34]-x[:,:,35])
        trust = .07+.48*x[:,:,34].clamp(0,1)
        logits = (self.spec["gain_scale"]*(.8+.4*confidence[:,None])*gain
                  +self.spec["neural_scale"]*trust*delta+self.spec["anchor_bonus"]*anchor
                  +self.spec["prior_weight"]*x[:,:,33].clamp(-2,0))
        return logits.masked_fill(~mask,-1e9),self.value(context).squeeze(1),atoms

    @torch.no_grad()
    def act_public(self,state):
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:
            raise ValueError("An arrived-only state with legal commitments is required")
        index = 0
        if len(state.raw_actions)>1:
            frame,_ = evidence_frame(state,self.spec)
            index = int(self(*pack([frame]))[0].argmax())
        t,m,j = state.raw_actions[index]
        return Wait() if t<0 else Dispatch(int(state.original_ids[j]),int(m))
