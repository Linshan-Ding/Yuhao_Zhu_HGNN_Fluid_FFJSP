import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from agent.query_dispatch import ADVISER,CHEAP,RELATION
from agent.tree_dispatch import ALTERNATIVE,ERROR,LOW,MASK,MEAN,TOTAL,TreeActorCritic,pack_tree
from agent.tree_baseline import conservative_choice
from configs.experiment import ROOT
from dispatch_experience_tree import ExperienceTree
from train_drl_epochs import read
from tree_policy_learning import WholeShopPortfolio


def test_shared_public_suffix_backs_up_only_future_orders():
    graph=ExperienceTree()
    graph.menu(b'early',1);graph.menu(b'other',1);graph.menu(b'join',2)
    graph.observe([(b'early',0,2),(b'join',0,3)],4)
    graph.observe([(b'other',0,0),(b'join',1,2)],7)
    assert graph.value(b'early',4,{})==6
    assert graph.value(b'other',4,{})==7
    assert graph.nodes[b'early'][0].maximum==2
    with pytest.raises(ValueError,match='successors'):
        graph.observe([(b'early',0,2),(b'join',0,4)],5)


def test_recourse_policy_masks_padding_and_keeps_advisers_action_aligned():
    torch.set_num_threads(1);torch.manual_seed(9315)
    model=TreeActorCritic(read(ROOT/'configs/drl_rounds/r12.json')).eval()
    rng=np.random.default_rng(109);f=rng.normal(size=(4,TOTAL)).astype(np.float32);f[:,CHEAP:]=0
    f[:,RELATION]=3;f[0,CHEAP]=1;f[1,ADVISER]=1;f[2,ALTERNATIVE]=1;f[:,MASK]=1
    f[2,[MEAN,ERROR,LOW]]=[.5,.125,.25]
    pair=f[[0,1]].copy();pair[1,ALTERNATIVE]=1;perm=np.asarray([2,0,3,1])
    for view in ('deep','prior_only','cheap_only','six_only','transfer_only','neural_only'):
        model.view=view;v,c=model(*pack_tree([f,pair]));a,d=model(*pack_tree([f[perm]]))
        torch.testing.assert_close(v[0,perm],a[0],atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(c[0],d[0]);assert (v[1,2:]<-1e8).all()
        if view in ('prior_only','cheap_only','six_only'):
            assert int(v[0].argmax())=={'prior_only':2,'cheap_only':0,'six_only':1}[view]
        if view=='prior_only':
            assert conservative_choice(f)==int(v[0].argmax())
            assert conservative_choice(f[perm])==int(a[0].argmax())


def test_backup_return_applies_only_against_its_observed_comparator():
    model=TreeActorCritic(read(ROOT/'configs/drl_rounds/r12.json')).eval()
    model.view='transfer_only';model.threshold.fill_(1e5);model.gain_threshold.fill_(.1)
    f=np.zeros((3,TOTAL),dtype=np.float32);f[:,RELATION]=3;f[:,MASK]=1
    f[0,CHEAP]=1;f[1,ADVISER]=1;f[2,ALTERNATIVE]=1
    f[2,[MEAN,ERROR,LOW]]=[.75,.125,.5]
    scores,_=model(*pack_tree([f]))
    assert int(scores[0].argmax())==0
    model.threshold.fill_(-1e5)
    scores,_=model(*pack_tree([f]))
    assert int(scores[0].argmax())==2


def test_complete_shop_reuse_checks_each_original_singleton_action():
    class NearTie(torch.nn.Module):
        def forward(self,x,mask):
            logits=torch.zeros(x.shape[:2])
            if len(x)==1:logits[0,1]=x[0,1,0]
            return logits,torch.zeros(len(x))
    model=NearTie();keep=np.zeros((2,TOTAL),np.float32);changed=keep.copy();changed[1,0]=1e-7
    portfolio=WholeShopPortfolio.__new__(WholeShopPortfolio);portfolio.reused=0;portfolio.retained_sha='previous-weights'
    first=dict(frames=[keep,keep],choices=[0,0]);second=dict(frames=[keep,changed],choices=[0,0])
    portfolio.retained=[first,second];replayed=[]
    def whole(model,i):
        replayed.append(i);return {'completed':12}
    portfolio.play=whole
    result=portfolio.evaluate(model)
    assert result==[first,{'completed':12}] and replayed==[1] and portfolio.reused==1
