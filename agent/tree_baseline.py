"""Non-neural comparators for the scheduling tree policy and its measured inference cost."""
import numpy as np

from agent.causal_six import strong_return
from agent.query_dispatch import ADVISER
from agent.tree_dispatch import ERROR,LOW,MASK,MEAN,encode_tree
from environment.interfaces import Dispatch,Wait
from environment.public import PublicSchedulingState


def conservative_choice(frame):
    lower=frame[:,MEAN]-frame[:,ERROR]
    eligible=np.flatnonzero((frame[:,MASK]>.5)&(frame[:,LOW]>=.25)&(lower>=.25))
    if not len(eligible):return int(frame[:,ADVISER].argmax())
    return int(max(eligible,key=lambda i:(lower[i],frame[i,106],-i)))


class RecourseReference:
    def __init__(self,spec,view):
        self.spec=spec;self.view=view

    def act_public(self,state):
        if not isinstance(state,PublicSchedulingState) or not state.raw_actions:raise ValueError('Expected a legal public decision')
        if len(state.raw_actions)==1:i=0
        elif self.view=='six_only':i=strong_return(state)[0]
        else:i=conservative_choice(encode_tree(state,self.spec)[0])
        t,m,o=state.raw_actions[i];return Wait() if t<0 else Dispatch(int(state.original_ids[o]),int(m))
