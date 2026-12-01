"""Learn paired terminal values and validate dispatch changes on protected public menus."""
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize

from agent.dispatch_actor_critic import behavior
from agent.query_dispatch import ADVISER,CHEAP,PairedReturn,pack
from forecast_projection import threadpool_limits
from result.storage import digest
from train_drl_epochs import ROOT,read


class CounterfactualCorpus:
    def __init__(self,asset=None):
        path=Path(asset) if asset else ROOT/'configs/drl_rounds/assets/r11_paired_returns.npz'
        self.meta=read(path.with_suffix('.json'))
        if self.meta['asset_sha256']!=digest(path):raise ValueError('Counterfactual training asset changed')
        with np.load(path,allow_pickle=False) as data:
            self.a,self.b,self.g,self.y=[torch.from_numpy(data[k]) for k in ('a','b','g','y')]
            self.shop,self.size=data['shop'],data['size'];self.background=self.menus(data['background'],data['offset'])
            self.contests=self.menus(data['disputes'],data['dispute_offset'])
        train=np.flatnonzero(self.shop<180);self.fit=np.unique(self.shop[train]);self.rows={int(s):np.flatnonzero(self.shop==s) for s in self.fit}
        if len(self.contests)!=len(self.y) or len(self.background)!=self.meta['background_menus'] or not np.all(self.shop<216):
            raise ValueError('Incompatible paired terminal outcomes')

    @staticmethod
    def menus(value,offset):return [value[lo:hi] for lo,hi in zip(offset[:-1],offset[1:],strict=True)]

    def sample(self,rng,count):return np.array([rng.choice(self.rows[k]) for k in rng.choice(self.fit,count)])

    def pretrain(self,model,spec):
        for i in range(len(model.returns)):
            seed=i+1;torch.manual_seed(seed);rng=np.random.default_rng(np.random.SeedSequence([8671241,seed]));head=PairedReturn()
            opt=torch.optim.AdamW(head.parameters(),lr=.00045,weight_decay=.035);head.train()
            for step in range(spec['fit_steps']):
                if step==450:
                    for group in opt.param_groups:group['lr']=.00015
                ix=self.sample(rng,48);estimate,events=head(self.a[ix],self.b[ix],self.g[ix]);y=self.y[ix]
                loss=.65*F.mse_loss(estimate,y)+.16*F.cross_entropy(events,(y.sign()+1).long())
                loss+=.19*F.smooth_l1_loss(estimate,y,beta=.7)+.20*estimate.square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step()
            model.returns[i].load_state_dict(head.state_dict());model.returns[i].requires_grad_(False)
        model.eval()
        with torch.no_grad():q=torch.stack([h(self.a,self.b,self.g)[0] for h in model.returns]).mean(0).numpy()
        scores=[];y=self.y.numpy();ids=range(180,216)
        def utility(v):return np.array([np.sum(v[self.shop==j])/self.size[self.shop==j][0] if np.any(self.shop==j) else 0. for j in ids])
        reference=utility(y);constant=reference if reference.mean()>=0 else np.zeros(len(reference))
        for t in (-1e5,-.35,-.18,-.1,-.05,0.,.05,.10,.18,.35,1e5):
            v=utility(y*(q>t));se=np.std(v-constant,ddof=1)/math.sqrt(len(v));scores.append((v.mean()-.5*se,-abs(t),t))
        threshold=max(scores)[2];model.threshold.fill_(threshold)
        return dict(optimizer_steps=spec['fit_steps']*spec['return_heads'],threshold=threshold,
                    fitting_rows=int((self.shop<180).sum()),tuning_rows=int((self.shop>=180).sum()),fitting_shops=180,tuning_shops=36)


@torch.no_grad()
def policy_choices(model,frames):
    chosen=[]
    for i in range(0,len(frames),96):
        logits,_=model(*pack(frames[i:i+96]));chosen.extend(logits.argmax(1).tolist())
    return np.asarray(chosen)


class Protection:
    def __init__(self,model,corpus,spec):
        self.corpus=corpus;self.menus=corpus.background;self.original=policy_choices(model,self.menus)
        # Keep the 36 tuning shops out of gradient updates and out of fixed-return proposal acceptance.
        fit=np.flatnonzero(corpus.shop<180);self.ids=fit;self.pairs=[corpus.contests[i] for i in fit]
        self.bases=np.array([x[:,CHEAP].argmax() for x in self.pairs]);self.choices=np.array([x[:,ADVISER].argmax() for x in self.pairs]);self.returns=corpus.y[fit].numpy()
        self.weights=1/(180*corpus.size[fit]);self.original_evidence=self.evidence(model)
        sums=np.zeros((spec['projection_width'],spec['projection_width']));count=0
        with torch.no_grad(),threadpool_limits(limits=1):
            for i in range(0,len(self.menus),96):
                x,m=pack(self.menus[i:i+96]);logits,_,phi,_=model.components(x,m)
                pi=(logits/.85).softmax(1);center=(pi[:,:,None]*phi).sum(1,keepdim=True)
                design=((phi-center)*pi.sqrt()[:,:,None]).numpy()[m.numpy()].astype(float)
                sums+=design.T@design;count+=len(x)
            self.chol=cho_factor(sums/count+np.eye(len(sums))*spec['fisher_damping'],lower=True,check_finite=False)

    def evidence(self,model):
        decisions=policy_choices(model,self.pairs);chosen=decisions==self.choices
        unknown=(decisions!=self.bases)&~chosen
        return dict(utility=float(np.sum(self.weights*(self.returns*chosen-self.corpus.meta.get('unsupported_charge',.15)*unknown))),
                    unsupported=int(unknown.sum()),adopted=int(chosen.sum()),changed_rate=float(np.mean(policy_choices(model,self.menus)!=self.original)))

    @torch.no_grad()
    def project(self,model,path,spec):
        if not path:return dict(constraints=0,objective=0.,max_violation=0.)
        scores,_,phi,_=model.components(*pack([f for f,_ in path]));score=scores.numpy();basis=phi.numpy();d=[];y=[]
        for i,(f,a) in enumerate(path):
            for b in range(len(f)):
                if b==a:continue
                direction=basis[i,a]-basis[i,b]
                if direction@direction>1e-12:d.append(direction);y.append(spec['trajectory_margin']-(score[i,a]-score[i,b]))
        if not d:return dict(constraints=0,objective=0.,max_violation=0.)
        d=np.asarray(d,dtype=float);y=np.asarray(y,dtype=float)
        with threadpool_limits(limits=1):
            inv=cho_solve(self.chol,d.T,check_finite=False);gram=d@inv
            def objective(v):
                g=gram@v;return .5*v@g-v@y,g-y
            sol=minimize(objective,np.zeros(len(y)),jac=True,method='L-BFGS-B',bounds=[(0,350.)]*len(y),
                         options={'maxiter':350,'ftol':1e-13,'gtol':1e-7,'maxls':40});delta=inv@sol.x
        if not np.isfinite(delta).all():raise FloatingPointError('Invalid projected policy weights')
        model.projection.weight.add_(torch.from_numpy(delta.astype(np.float32))[None,:])
        return dict(constraints=len(y),objective=float(sol.x@gram@sol.x),max_violation=float(np.maximum(y-d@delta,0.).max()))


def ppo_step(model,batch,corpus,pairs,spec,rng,temperature,epsilon):
    frames,actions,old,advantage,targets=batch;opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=spec['learning_rate'])
    history=[]
    for _ in range(spec['ppo_passes']):
        shuffled=rng.permutation(len(frames))
        for start in range(0,len(frames),spec['minibatch']):
            ids=shuffled[start:start+spec['minibatch']];x,m=pack([frames[i] for i in ids]);logits,v=model(x,m)
            prob,logp=behavior(logits,m,temperature,epsilon);now=logp[torch.arange(len(ids)),actions[ids]];ratio=(now-old[ids]).exp()
            actor=-torch.minimum(ratio*advantage[ids],ratio.clamp(.82,1.18)*advantage[ids]).mean();critic=F.smooth_l1_loss(v,targets[ids]);entropy=-(prob*logp).sum(1).mean()
            ix=corpus.sample(rng,48);samples=[corpus.contests[j] for j in ix];xx,mm=pack(samples);ll,_,_,base=model.components(xx,mm)
            a=xx[:,:,CHEAP].argmax(1);b=xx[:,:,ADVISER].argmax(1);rows=torch.arange(len(a));d=corpus.y[ix]
            # A complete-shop paired outcome is a directional target for the odds of using the adviser.
            signed=d.sign();peer=(ll[rows,b]-ll[rows,a]).clamp(-8.,8.)
            paired=(signed.abs()*F.softplus(-signed*peer)+.06*(peer-(base[rows,b]-base[rows,a]).detach()).square()).mean()
            real=ll.new_zeros(())
            if pairs:
                z,zm=pack([f for f,_,_,_ in pairs]);l,_=model(z,zm);a,b,d=zip(*[(a,b,d) for _,a,b,d in pairs]);s=torch.tensor(d,dtype=torch.float32).sign()
                tr=torch.arange(len(pairs));real=(s.abs()*F.softplus(-s*(l[tr,list(b)]-l[tr,list(a)]))).mean()
            loss=actor+.18*critic-.015*entropy+.14*paired+.14*real
            opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
            if not torch.isfinite(norm):raise FloatingPointError('Invalid scheduling PPO gradient')
            opt.step();history.append([v.detach().item() for v in (actor,critic,entropy,norm,((ratio-1)-(now-old[ids])).mean(),paired,real)])
    return dict(zip(('actor_loss','critic_loss','entropy','gradient_norm','approx_kl','paired_loss','intervention_loss'),np.mean(history,axis=0)),optimizer_steps=len(history))
