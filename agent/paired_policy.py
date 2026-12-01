"""Learn the return from a feasible deviation using matched stochastic continuations."""
import torch
from torch import nn
from torch.nn import functional as F

from agent.neural_planning import NeuralPlanningActor
from environment.interfaces import Dispatch, Wait


class PairedSearchPolicy:
    def __init__(self,spec):
        self.spec=spec

    def act_public(self,state):
        from agent.paired_option_value import paired_frame,reference_score
        index=0
        if len(state.raw_actions)>1:
            index=int(reference_score(paired_frame(state,self.spec)).argmax())
        task,machine,order=state.raw_actions[index]
        return Wait() if task<0 else Dispatch(int(state.original_ids[order]),int(machine))


class PairedImprovementActor(NeuralPlanningActor):
    """The ensemble learns differences in on-time order counts on common sampled futures."""
    def __init__(self,spec):
        super().__init__(spec)
        from agent.option_search import fixed_option_parameters
        # Start the executable option at the cost-matched physical controller.
        # Both the controller and its delayed target subsequently receive RL updates.
        packed=torch.tensor(fixed_option_parameters().copy())
        offset=0
        with torch.no_grad():
            for param in self.continuation.parameters():
                param.copy_(packed[offset:offset+param.numel()].reshape_as(param))
                offset+=param.numel()
            if offset!=packed.numel():
                raise ValueError('Continuation architecture and native parameter pack disagree')
            self.target.load_state_dict(self.continuation.state_dict())
            self.reliability[-1].bias.fill_(-2.)
        width=spec['width']
        self.gains=nn.ModuleList(nn.Sequential(nn.Linear(width,width//2),nn.SiLU(),nn.Linear(width//2,1))
                                 for _ in range(3))
        for head in self.gains:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.calibration=nn.Parameter(torch.zeros(8))

    def frame(self,state,base=None):
        from agent.neural_continuation import pack_parameters
        from agent.paired_option_value import paired_frame
        if self._packed is None:
            self._packed=pack_parameters(self.target)
        return paired_frame(state,self.spec,self._packed,base)

    def decision_values(self,x,mask):
        from agent.paired_option_value import reference_score
        x=x.clamp(-12,12)
        n=mask.sum(1,keepdim=True)
        h=self.embed(x)
        mean=(h*mask.unsqueeze(2)).sum(1)/n
        weights=(self.query(h)@self.key(h).transpose(1,2))/h.shape[-1]**.5
        others=weights.masked_fill(~mask[:,None,:],-1e9).softmax(2)@self.value(h)
        decision=self.fuse(torch.cat((h,others,h-mean[:,None,:]),2))
        top=h.masked_fill(~mask.unsqueeze(2),-1e9).amax(1)
        value=self.critic(torch.cat((mean,top),1)).squeeze(1)
        dist=self.distribution(decision)
        gaps=torch.cat((torch.zeros_like(dist[:,:,:1]),F.softplus(dist[:,:,1:]).cumsum(2)*.25),2)
        q=dist[:,:,:1]+gaps
        q=q+(value-(q[:,:,2]*mask).sum(1)/n[:,0])[:,None,None]

        # Differences are defined against the same legal reference action as the model simulations.
        prior=x[:,:,28].masked_fill(~mask,-1e9)
        tied=(prior==prior.amax(1,keepdim=True))&mask
        anchor_weights=tied/tied.sum(1,keepdim=True)
        head=torch.cat([m(decision) for m in self.gains],2)
        residual=head-(head*anchor_weights.unsqueeze(2)).sum(1,keepdim=True)
        estimates=x[:,:,38:39]+residual
        disagreement=estimates.std(2,unbiased=False)
        context=(x[:,:,[20,21,33,36]]*mask.unsqueeze(2)).sum(1)/n
        weight=(self.reliability(context)+self.calibration[0]).sigmoid()
        features=torch.stack((x[:,:,32]-x[:,:,30],x[:,:,34],x[:,:,35],x[:,:,37]-.5,
                              x[:,:,39]-x[:,:,29],x[:,:,38]-x[:,:,29],x[:,:,36]),2)
        features=features-(features*anchor_weights.unsqueeze(2)).sum(1,keepdim=True)
        direct=reference_score(x)
        adjust=estimates.mean(2)-direct
        risk=1+x[:,:,33].clamp_min(0)+disagreement
        supported=weight*adjust/risk+.32*(features.clamp(-2,2)*self.calibration[1:].tanh()).sum(2)
        root=self.readout(decision).squeeze(2)+self.spec['q_gain']*(.7*q[:,:,2]+.3*q[:,:,0])
        root=root-(root*anchor_weights).sum(1,keepdim=True)
        radius=self.spec['correction_radius']
        deep=self.spec['advantage_gain']*supported+radius*(root/radius).tanh()
        logits=self.skip(direct.unsqueeze(2)).squeeze(2)+deep
        return logits.masked_fill(~mask,-1e9),value,q,estimates

    def outputs(self,x,mask):
        return self.decision_values(x,mask)[:3]
