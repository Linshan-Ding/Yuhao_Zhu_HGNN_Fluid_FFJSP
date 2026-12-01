"""Bellman targets from realized edges and clipped policy updates from complete live rollouts."""
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F

from agent.dispatch_actor_critic import behavior
from agent.experience_graph import decision_features, pack
from environment.public import SchedulingEnv
from pack_experience_graph import ASSET, METADATA
from result.storage import digest
from train_drl_epochs import read


class TrainingReturns:
    def __init__(self):
        self.meta = read(METADATA)
        if digest(ASSET) != self.meta["sha256"]:
            raise ValueError("The generated population graph asset changed")
        with np.load(ASSET, allow_pickle=False) as data:
            offsets = data["offsets"]
            raw, values = data["frames"], data["returns"]
            self.frames = [raw[a:b] for a,b in zip(offsets[:-1],offsets[1:],strict=True)]
            self.returns = [v.astype(np.int32) for v in np.split(values,offsets[1:-1])]
            self.witness = data["witness"]
            self.reference = data["reference"]
        self.witnesses = np.flatnonzero(self.witness >= 0)
        self.branches = np.array([i for i,r in enumerate(self.returns) if np.count_nonzero(r != -32768)>1])
        self.strict = np.array([i for i in self.branches if np.ptp(self.returns[i][self.returns[i]!=-32768])>0])
        if not len(self.strict) or len(self.frames) != self.meta["nodes"]:
            raise ValueError("There are no measured differences in the sealed training population")

    def loss(self, model, rng, size):
        drawn = np.concatenate([rng.choice(part, size=size//3) for part in
                                (self.strict,self.branches,self.witnesses)])
        x, mask = pack([self.frames[i] for i in drawn])
        logits, _, atoms = model.outputs(x,mask)
        known = torch.zeros_like(mask)
        best = torch.zeros_like(mask)
        target = torch.zeros_like(mask,dtype=torch.long)
        for j,i in enumerate(drawn):
            q = self.returns[i]
            measured = q != -32768
            ref = self.reference[i]
            if ref < 0:
                ref = np.flatnonzero(measured)[self.frames[i][measured,28].argmax()]
            known[j,:len(q)] = torch.from_numpy(measured)
            best[j,:len(q)] = torch.from_numpy(measured & (q == q[measured].max()))
            target[j,:len(q)] = torch.from_numpy((q-q[ref]).clip(-2,2).astype(np.int64)+2)
        ranked = (logits.masked_fill(~known,-torch.inf).logsumexp(1)
                  - logits.masked_fill(~best,-torch.inf).logsumexp(1)).mean()
        distribution = F.cross_entropy(atoms[known],target[known])
        guided = drawn[-size//3:]
        imitate = F.cross_entropy(logits[-len(guided):],torch.from_numpy(self.witness[guided].astype(np.int64)))
        return ranked + .35*distribution + .85*imitate


def current_state_key(env):
    # Training graph local to one immutable shop. Features and future physics depend on
    # current active work and past arrivals. The incremental reward excludes settled orders.
    from environment.env import WAITING, IN_PROCESS
    active = np.flatnonzero((env.status==WAITING)|(env.status==IN_PROCESS))
    return (env.now,active.tobytes(),env.stage[active].tobytes(),env.status[active].tobytes(),
            env.machine_busy_with.tobytes(),np.maximum(env.now,env.machine_free_at).tobytes(),tuple(env.candidate_actions()))


class TrajectoryGraph:
    def __init__(self):
        self.by_state = {}
        self.frames = []
        self.edges = []
        self.root = None
        self.initial_paid = None
        self.native = 0

    def observe(self, env):
        key = current_state_key(env)
        if key not in self.by_state:
            frame, cost = decision_features(env.public_state())
            self.native += cost
            self.by_state[key] = len(self.frames)
            self.frames.append(frame)
            self.edges.append({})
        return self.by_state[key]

    def commit(self, path, total):
        if not path:
            return
        if self.root is None:
            self.root, _, self.initial_paid = path[0]
        if (self.root,self.initial_paid) != (path[0][0],path[0][2]):
            raise ValueError("The training graph crossed two different shops")
        for (k,a,paid),(tail,_,later) in zip(path,[*path[1:],(-1,-1,total)],strict=True):
            edge = (tail,later-paid)
            if self.edges[k].setdefault(a,edge) != edge:
                raise ValueError("Equivalent scheduling transitions have different reward or successor")

    def solve(self):
        policy = {}
        @lru_cache(None)
        def value(k):
            if k == -1:
                return 0
            q = {a: delta+value(tail) for a,(tail,delta) in self.edges[k].items()}
            a = max(q, key=lambda j:(q[j],self.frames[k][j,28],-j))
            policy[k] = a
            return q[a]
        total = value(self.root) + self.initial_paid
        path = []
        k = self.root
        while k != -1:
            a = policy[k]
            path.append((k,a))
            k = self.edges[k][a][0]
        return total, path, policy


@torch.no_grad()
def rollout(model, shop, cfg, graph, cache, rng, temperature, epsilon, role, witness=(), policy=None):
    env = SchedulingEnv(shop,cfg)
    sample = role == "on_policy_ppo"
    prefix = int(rng.integers(len(witness))) if role == "branch_explore" and witness else -1
    actions, path, trace = [], [], []
    while not env.done:
        raw = env.candidate_actions()
        a = 0
        if len(raw)>1:
            k = graph.observe(env)
            if k not in cache:
                x,mask = pack([graph.frames[k]])
                logits,v = model(x,mask)
                pi,lp = behavior(logits,mask,temperature,epsilon)
                p = pi[0].double().numpy()
                cache[k] = (p/p.sum(),lp[0].numpy(),float(v[0]),int(logits.argmax()))
            p,logp,v,greedy = cache[k]
            if sample:
                a = int(rng.choice(len(p),p=p))
                trace.append((graph.frames[k],a,float(logp[a]),v,env.n_completed))
            elif role == "witness_replay" or (role == "branch_explore" and len(path)<prefix):
                if not witness or witness[len(path)][0] != k:
                    raise ValueError("The empirical witness did not reproduce its scheduling state")
                a = witness[len(path)][1]
            elif role == "branch_explore" and len(path)==prefix:
                others = np.flatnonzero(np.arange(len(p))!=witness[len(path)][1])
                alt = p[others]/p[others].sum()
                a = int(rng.choice(others,p=alt))
            elif role == "branch_explore":
                a = (policy or {}).get(k,greedy)
            else:
                a = greedy
            path.append((k,a,env.n_completed))
        actions.append(raw[a])
        env.step(raw[a])
    if env.truncated or np.any(env.order_outcome<0) or env.n_completed!=int(env.order_outcome.sum()):
        raise ValueError("An epoch ended with unsettled orders")
    total = int(env.n_completed)
    graph.commit(path,total)
    # Put all on-policy returns on the same scale without treating a 96-order shop as a fixed 24-order one.
    scale = np.sqrt(shop.order_count)
    training = [(frame,a,lp,v,(total-paid)/scale) for frame,a,lp,v,paid in trace]
    row = dict(role=role,completed=total,orders=shop.order_count,eta=total/shop.order_count,steps=env.step_count,
               actions=actions,waits=env.stats.noop_used,sampled_decisions=len(trace))
    return row, training


def ppo_loss(model, samples, rng, temperature, epsilon):
    all_adv = np.array([target-value for _,_,_,value,target in samples])
    ids = rng.integers(len(samples),size=96)
    sampled = [samples[i] for i in ids]
    frames, actions, old, _, returns = zip(*sampled,strict=True)
    advantage = torch.tensor(((all_adv[ids]-all_adv.mean())/max(float(all_adv.std()),1e-6)),dtype=torch.float32)
    logits, value = model(*pack(frames))
    mask = logits > -1e8
    pi, lp = behavior(logits,mask,temperature,epsilon)
    ratio_log = lp[torch.arange(len(sampled)),list(actions)] - torch.tensor(old,dtype=torch.float32)
    ratio = ratio_log.exp()
    actor = -torch.minimum(ratio*advantage,ratio.clamp(.82,1.18)*advantage).mean()
    critic = F.smooth_l1_loss(value,torch.tensor(returns,dtype=torch.float32))
    entropy = -(pi*lp).sum(1).mean()
    kl = ((ratio-1)-ratio_log).mean()
    return actor+.22*critic-.009*entropy, (actor,critic,entropy,kl)


def step(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(norm):
        raise FloatingPointError("Non-finite scheduling-policy gradient")
    optimizer.step()
    return float(norm)


def improve(model, optimizer, population, graph, witness, fixed, generated, rng, spec, temperature, epsilon):
    record = []
    for _ in range(spec["update_steps"]):
        a, metrics = ppo_loss(model,fixed,rng,temperature,epsilon)
        b, _ = ppo_loss(model,generated,rng,temperature,epsilon)
        pop = population.loss(model,rng,60)
        pairs = [witness[i] for i in rng.integers(len(witness),size=40)]
        scores,_ = model(*pack([graph.frames[k] for k,_ in pairs]))
        guide = F.cross_entropy(scores,torch.tensor([choice for _,choice in pairs]))
        norm = step(model,optimizer,.40*a+.60*b+1.25*pop+.47*guide)
        record.append([*[float(v.detach()) for v in metrics],float(pop.detach()),float(guide.detach()),norm])
    return dict(zip(("actor_loss","critic_loss","entropy","approx_kl","population_loss","fixed_witness_loss",
                     "gradient_norm"),np.mean(record,axis=0),strict=True))
