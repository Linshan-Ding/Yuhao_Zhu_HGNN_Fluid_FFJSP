"""Public action frames with paired, terminal-count evidence for a bounded intervention."""
from pathlib import Path

import numpy as np
import torch

from agent.closed_return import WORK_NAMES, closed_futures, fast_paired_counts
from agent.neural_continuation import native_logits
from agent.option_search import fixed_option_parameters
from agent.recourse_features import FEATURE_DIM, PRIOR_INDEX, _local_features, feature_names, public_catalog
from environment.public import PublicSchedulingState


INTERVENTION_NAMES = (*feature_names[:28], 'centered_r5_prior', 'r5_margin_to_anchor',
                      'query_role_0_other_1_alternative_2_anchor', 'first_scramble_mean_count_margin',
                      'second_scramble_mean_count_margin', 'mean_count_margin', 'scramble_standard_error',
                      'positive_draw_share', 'negative_draw_share', 'fixed_local_logit_margin',
                      'worst_scramble_mean_count_margin', 'best_scramble_mean_count_margin')
DEFAULT_SEED = 451901
DEFAULT_GAP = 1.0
DEFAULT_ASSET = Path(__file__).resolve().parents[1] / 'configs' / 'drl_rounds' / 'assets' / 'r09_closed_train.npz'


def query_rows(raw_actions, prior, fixed_scores, gap=DEFAULT_GAP):
    """Choose up to four published action rows, entirely from public comparisons.

    The extra ranked competitors are restricted to those guaranteed to be
    observed by the engineering corpus's top-plus-random sampling scheme. This
    makes the deployment row selection exactly reproducible from recorded rows.
    If no contender shares the anchor's order/machine or a legal wait, or if
    every selected alternative trails the anchor by more than gap, keep only
    the anchor. Its paired margin is analytically zero in every scenario.
    """
    prior = np.asarray(prior)
    fixed_scores = np.asarray(fixed_scores)
    if prior.shape!=(len(raw_actions),) or fixed_scores.shape!=prior.shape:
        raise ValueError('One prior and physical score are required for each legal action')
    if gap is not None and (np.isnan(gap) or gap<0):
        raise ValueError('The public prior-gap cutoff must be nonnegative')
    if not len(prior):
        return np.empty(0,dtype=np.int32)
    anchor = int(np.argmax(prior))
    local = int(np.argmax(fixed_scores))
    task, machine, order = raw_actions[anchor]
    rivals = [i for i,(t,m,o) in enumerate(raw_actions)
              if i!=anchor and (task<0 or t<0 or m==machine or o==order)]
    if not rivals:
        return np.array([anchor],dtype=np.int32)
    rivals.sort(key=lambda i:(-prior[i], i))
    chosen = list(dict.fromkeys((anchor,local,rivals[0])))
    remaining = [i for i in rivals if i not in chosen]
    slots = 4-len(chosen)
    if len(remaining)<=slots:
        chosen.extend(remaining)
    else:
        chosen.extend(remaining[:max(slots-1,0)])
    if gap is not None and prior[anchor]-np.max(prior[chosen[1:]])>gap:
        chosen = [anchor]
    return np.asarray(chosen,dtype=np.int32)


def frame_from_margins(base, fixed_scores, choices, margins):
    """Pack eight scenario-by-action terminal differences in the online/offline format.

    Each complete four-row block is one randomized Sobol replicate. Unqueried
    rows are zero in rollout-only columns. The root anchor has a unique role 2.
    """
    base = np.asarray(base)
    local = np.asarray(fixed_scores)
    choices = np.asarray(choices,dtype=np.int64)
    margins = np.asarray(margins,dtype=np.float64)
    n = len(base)
    if base.shape!=(n,FEATURE_DIM) or local.shape!=(n,) or margins.shape!=(8,len(choices)):
        raise ValueError('Base frame, fixed scores and eight paired returns must align to the chosen action rows')
    frame = np.zeros((n,FEATURE_DIM),dtype=np.float32)
    frame[:, :29] = base[:, :29]
    if not n:
        if len(choices):
            raise ValueError('A terminal state has no query rows')
        return frame
    if (not len(choices) or len(np.unique(choices))!=len(choices) or np.any(choices<0) or np.any(choices>=n)
            or choices[0]!=np.argmax(base[:,PRIOR_INDEX]) or np.any(margins[:,0]!=0)):
        raise ValueError('Distinct legal rows must start with the R5 anchor and its zero margin')
    anchor = choices[0]
    frame[:,29] = base[:,PRIOR_INDEX]-base[anchor,PRIOR_INDEX]
    frame[:,37] = local-local[anchor]
    frame[choices,30] = 1
    frame[anchor,30] = 2
    means = margins.reshape(2,4,len(choices)).mean(axis=1)
    frame[choices,31:33] = means.T
    frame[choices,33] = means.mean(axis=0)
    frame[choices,34] = np.abs(means[0]-means[1])/2
    frame[choices,35] = (margins>0).mean(axis=0)
    frame[choices,36] = (margins<0).mean(axis=0)
    frame[choices,38] = means.min(axis=0)
    frame[choices,39] = means.max(axis=0)
    return frame


def intervention_diagnostics(state,spec=None,base=None):
    """Return the public [legal,40] frame and work in additional model decisions.

    R5 encoding, fixed physical scoring and exact search of sampled continuations
    are shared by the learned actor and the fixed reference. Model-step counts
    here cover the extra terminal estimation, excluding the inherited R5 encoder.
    """
    if not isinstance(state,PublicSchedulingState):
        raise TypeError('Intervention frames require a public decision state')
    spec = {} if spec is None else spec
    n = len(state.raw_actions)
    supplied = base is not None
    if base is None:
        if n>1:
            from agent.search_value import search_features
            base = search_features(state,{'demand_weight':spec.get('demand_weight',.6)})
        elif n:
            base = _local_features(state,public_catalog(state))
            base[:,PRIOR_INDEX] = 0.
        else:
            base = np.empty((0,FEATURE_DIM),dtype=np.float32)
    if np.shape(base)!=(n,FEATURE_DIM):
        raise ValueError('base must be the original action-aligned R5 search_features frame')
    base=np.asarray(base)
    physical = native_logits(state,fixed_option_parameters()) if n>1 else np.zeros(n,dtype=np.float32)
    chosen = query_rows(state.raw_actions,base[:,PRIOR_INDEX],physical,spec.get('closed_gap',DEFAULT_GAP))
    work = dict.fromkeys((*WORK_NAMES,'beam_model_steps','total_model_steps'),0)
    margins = np.zeros((8,len(chosen)),dtype=np.int32)
    if len(chosen)>1:
        worlds = closed_futures(state,spec.get('closed_seed',DEFAULT_SEED))
        batch = fast_paired_counts(state,chosen,worlds)
        work = batch.work
        margins = batch.margins
    frame = frame_from_margins(base,physical,chosen,margins)
    return frame,dict(anchor=int(chosen[0]) if n else None,queried_rows=chosen.tolist(),
                      rollout_scenarios=8 if len(chosen)>1 else 0,base_supplied=supplied,work=work)


def intervention_frame(state,spec=None,base=None):
    return intervention_diagnostics(state,spec,base)[0]


def coherent_reference(x,mask=None):
    """Score an override only when its two separate four-draw means are positive.

    Exact R5 ties fall to the explicitly encoded anchor, including after action
    permutation. Other unsupported actions retain their signed R5 score gaps.
    """
    if isinstance(x,torch.Tensor):
        margin=x[...,29]
        tie=(x[...,30]!=2)&(margin==0)
        fallback=torch.where(tie,-torch.finfo(x.dtype).eps,margin)
        supported=(x[...,30]==1)&(x[...,31]>0)&(x[...,32]>0)
        result=torch.where(supported,x[...,33],fallback)
        return result if mask is None else result.masked_fill(~mask,-torch.inf)
    x=np.asarray(x)
    margin=x[...,29]
    fallback=np.where((x[...,30]!=2)&(margin==0),-np.finfo(x.dtype).eps,margin)
    supported=(x[...,30]==1)&(x[...,31]>0)&(x[...,32]>0)
    result=np.where(supported,x[...,33],fallback)
    return result if mask is None else np.where(mask,result,-np.inf)


def corpus_frames(*,split='train',swap=False,path=None):
    """List of (frame, alternative row, anchor row, held mean, P(nonzero), shop).

    The asset contains only subjects in the engineering corpus's original
    training partition. Disjoint groups are reserved internally for calibration.
    swap=True adds the reversed independent input/target halves to training.
    Both directions retain the same shop group and the same original snapshot.
    """
    if split not in ('train','calibration') or (swap and split!='train'):
        raise ValueError('Use train or calibration; half-swapping is restricted to training')
    with np.load(DEFAULT_ASSET if path is None else path,allow_pickle=False) as archive:
        frames=archive['x']
        target=archive['target_draws']
        offsets=archive['offsets']
        anchor=archive['anchor']
        groups=archive['group']
        partitions=archive['split']
    rows=[]
    for i in np.flatnonzero(partitions==(0 if split=='train' else 1)):
        lo,hi=offsets[i:i+2]
        for orientation in range(2 if swap else 1):
            frame=frames[orientation,lo:hi]
            for alt in np.flatnonzero(frame[:,30]==1):
                delta=target[orientation,lo+alt]
                rows.append((frame,int(alt),int(anchor[i]),float(delta.mean()),float(np.count_nonzero(delta)/8),int(groups[i])))
    return rows
