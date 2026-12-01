"""State-dependent capacity prices, empirical action values, and paired policy gradients."""
import numpy as np
import torch
from torch.nn import functional as F

from agent.dispatch_actor_critic import behavior
from agent.experience_graph import pack
from agent.price_actor import price_frame
from experience_graph_learning import TrainingReturns, TrajectoryGraph, current_state_key, ppo_loss, step
from pack_resource_price_returns import ASSET, METADATA
from result.storage import digest
from train_drl_epochs import read


class PriceReturns(TrainingReturns):
    def __init__(self):
        self.meta = read(METADATA)
        if self.meta["sha256"] != digest(ASSET):
            raise ValueError("The capacity-price corpus changed")
        with np.load(ASSET,allow_pickle=False) as z:
            splits = z["offsets"][1:-1]
            self.frames = np.split(z["frames"],splits)
            self.returns = np.split(z["returns"].astype(np.int32),splits)
            self.reference, self.witness = z["reference"],z["witness"]
        self.witnesses = np.flatnonzero(self.witness>=0)
        self.branches = np.asarray([i for i,r in enumerate(self.returns) if np.count_nonzero(r!=-32768)>1])
        self.strict = np.asarray([i for i in self.branches if np.ptp(self.returns[i][self.returns[i]!=-32768])>0])
        if not len(self.strict) or len(self.frames)!=self.meta["nodes"]:
            raise ValueError("The sealed population lacks measured branch differences")


class PriceGraph(TrajectoryGraph):
    def observe(self, env):
        key = current_state_key(env)
        if key not in self.by_state:
            frame, nodes, six_work = price_frame(env.public_state())
            self.native += nodes + six_work
            self.by_state[key] = len(self.frames)
            self.frames.append(frame)
            self.edges.append({})
        return self.by_state[key]


def paired_loss(model, episodes, rng, temperature, epsilon):
    # The same deterministic reference on the same immutable shop is independent of the
    # sampled actions. Keep its terminal advantage intact across all decisions in a route.
    chosen, gains = [], []
    for trace, relative_return in episodes:
        if trace:
            chosen.extend(trace[i] for i in rng.integers(len(trace), size=48))
            gains.extend([relative_return*len(trace)]*48)
    if not chosen:
        return next(model.parameters()).sum()*0
    frames, actions, old, _, _ = zip(*chosen,strict=True)
    x,mask = pack(frames)
    logits,_ = model(x,mask)
    _,logp = behavior(logits,mask,temperature,epsilon)
    ratio = (logp[torch.arange(len(chosen)),list(actions)]-torch.as_tensor(old,dtype=torch.float32)).exp()
    # Constant scaling leaves the likelihood-ratio estimate of total return unchanged up to scale.
    advantage = torch.tensor(gains,dtype=torch.float32)/32.
    return -torch.minimum(ratio*advantage,ratio.clamp(.82,1.18)*advantage).mean()


def improve_price(model, optimizer, population, graph, witness, fixed, paired, rng, spec, temperature, epsilon):
    record = []
    generated = [v for trajectory,_ in paired for v in trajectory]
    for _ in range(spec["update_steps"]):
        fixed_ppo, metrics = ppo_loss(model,fixed,rng,temperature,epsilon)
        generated_ppo,_ = ppo_loss(model,generated,rng,temperature,epsilon)
        paired_pg = paired_loss(model,paired,rng,temperature,epsilon)
        population_loss = population.loss(model,rng,72)
        target = [witness[i] for i in rng.integers(len(witness),size=40)]
        scores,_ = model(*pack([graph.frames[k] for k,_ in target]))
        guide = F.cross_entropy(scores,torch.tensor([a for _,a in target]))
        gradient = step(model,optimizer,.30*fixed_ppo+.40*generated_ppo+.45*paired_pg
                        +population_loss+.40*guide)
        record.append([*[float(v.detach()) for v in metrics],float(paired_pg.detach()),
                       float(population_loss.detach()),float(guide.detach()),gradient])
    return dict(zip(("actor_loss","critic_loss","entropy","approx_kl","paired_policy_loss","population_loss",
                     "fixed_witness_loss","gradient_norm"),np.mean(record,axis=0),strict=True))
