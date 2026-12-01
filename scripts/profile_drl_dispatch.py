"""Measure policies on the same contested public states, in interleaved order on one CPU thread."""
import argparse
import time

from _bootstrap import ROOT
import numpy as np
import torch

from agent.observation import observe
from configs.experiment import config, environment_config
from environment.public import SchedulingEnv
from evaluate_drl_epochs import cases, deep_entries, load, roster
from result.evaluation import infer
from result.storage import atomic_json,digest
from train_drl_epochs import STUDY,read,round_path


def profile(number):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    chosen = [deep_entries(number)[0], deep_entries(number,'initial')[0], deep_entries(number,'prior_only')[0],
              next(e for e in roster() if e.method=='legal_rollout'),
              next(e for e in roster() if e.family=='fixed' and e.method=='ppo' and e.seed==1)]
    architecture=read(round_path(number)/'freeze.json')['spec'].get('architecture')
    if architecture in ('neural_planning','option_iteration','paired_policy'):
        chosen.append(deep_entries(number,'reset_continuation')[0])
    if architecture in ('option_iteration','paired_policy','intervention_actor','forecast_actor'):
        chosen.append(deep_entries(number,'shallow_prior')[0])
    if architecture in ('intervention_actor','forecast_actor'):
        chosen.extend(deep_entries(number,mode)[0] for mode in ('paired_search','option_prior'))
    if architecture=='forecast_actor':
        chosen.extend(deep_entries(number,mode)[0] for mode in ('closed_search','attainable_only'))
    if architecture in ('query_actor','population_tree'):
        chosen.extend(deep_entries(number,mode)[0] for mode in ('cheap_only','transfer_only','closed_search'))
    if architecture=='population_tree':chosen.append(deep_entries(number,'six_only')[0])
    if architecture=='reference_advantage':
        chosen.extend(deep_entries(number,mode)[0] for mode in ('cheap_only','cohort_only','actor_only','six_only','closed_search'))
    if architecture=='experience_graph':
        chosen.extend(deep_entries(number,mode)[0] for mode in ('no_atoms','six_only'))
    elif architecture=='resource_price':
        chosen.extend(deep_entries(number,mode)[0] for mode in ('uniform_prices','prices_only','six_only'))
    elif architecture=='option_quantile_q':
        chosen.extend(deep_entries(number,mode)[0] for mode in ('single_continuation','average_continuation'))
    models = {f'{e.family}/{e.method}':load(e) for e in chosen}
    if architecture in ('resource_price','option_quantile_q'):
        from agent.tree_baseline import RecourseReference
        models['native/six_arrival']=(RecourseReference({},'six_only'),True)
    planner = models['planner/legal_rollout'][0]
    states = []
    for meta, inst in cases(1):
        env = SchedulingEnv(inst, environment_config(config()))
        contested = []
        while not env.done:
            public = env.public_state()
            if len(public.raw_actions)>1:
                contested.append(public)
            env.step(planner.act_public(public))
        if contested:
            count = min(5,len(contested))
            for i in np.linspace(0,len(contested)-1,count,dtype=int):
                states.append((meta['case'],contested[i]))
    names = list(models)
    def act(name,state):
        model,public = models[name]
        if public:
            return model.act_public(state)
        obs=observe(state)
        return obs.actions.actions[infer(model,obs)[0]]
    for name in names:
        act(name,states[0][1])
    rng=np.random.default_rng(371)
    timing={n:[] for n in names}; different={n:0 for n in names}
    matched=[]
    for case_name,state in states:
        response={}
        for rep in range(3):
            for name in rng.permutation(names).tolist():
                start=time.perf_counter_ns()
                answer=act(name,state)
                timing[name].append((time.perf_counter_ns()-start)/1e6)
                if rep and response[name]!=answer:
                    raise ValueError('Deterministic action changed across timing repetitions')
                response[name]=answer
        for name in names:
            different[name]+=int(response[name]!=response[names[0]])
        if 'native/six_arrival' in models:
            view='six_only' if architecture=='resource_price' else 'prior_only'
            if response['native/six_arrival']!=response[f'{view}/r{number:02}']:
                raise ValueError('Standalone and ablation six-arrival decisions disagree')
        matched.append(dict(case=case_name,visible_orders=len(state.status),legal_actions=len(state.raw_actions),
                            milliseconds={k:v[-3:] for k,v in timing.items()}))
    metrics={name:dict(mean_ms=np.mean(v),median_ms=np.median(v),p95_ms=np.quantile(v,.95),
                       different_from_trained=different[name]) for name,v in timing.items()}
    out=dict(round=number,seed=1,states=len(states),cases=len({s[0] for s in states}),repeats=3,
             source='evenly spaced contested states from the former legal rollout planner on development and CS24',
             public_capture='precomputed and shared',timing='single CPU thread, interleaved perf_counter_ns',
             metrics=metrics,matched_states=matched,benchmark_source_sha256=digest(__file__),
             completed_seed_sha256=digest(deep_entries(number)[0].run/'complete.json'))
    if architecture=='paired_policy':
        from agent.neural_continuation import pack_parameters
        from agent.paired_option_value import paired_diagnostics
        from agent.search_value import search_features
        policy=models[f'deep/r{number:02}'][0]
        packed=pack_parameters(policy.target)
        work={'trained':[],'matched_search':[]}
        for _,public in states:
            base=search_features(public,policy.spec)
            for kind,params in [('trained',packed),('matched_search',None)]:
                _,detail=paired_diagnostics(public,policy.spec,params,base)
                work[kind].append(detail['work'])
        aggregate={}
        for kind,measured in work.items():
            aggregate[kind]={}
            for field in ('total_steps','high_inner_steps','total_candidate_scores'):
                values=[row[field] for row in measured]
                aggregate[kind][field]=dict(mean=float(np.mean(values)),median=float(np.median(values)),
                                            p95=float(np.quantile(values,.95)))
        out['paired_search_work']={
            'scope':'additional model paths per contested public decision, excluding the shared beam/demand encoder',
            'nodes_per_decision':dict(low=policy.spec['paired_replicates']*policy.spec['paired_low_per_rep'],
                                      high=policy.spec['paired_replicates']*policy.spec['paired_high_per_rep']),
            'methods':aggregate}
    if architecture=='intervention_actor':
        from agent.intervention_frame import intervention_diagnostics
        policy=models[f'deep/r{number:02}'][0]
        details=[intervention_diagnostics(public,policy.spec)[1] for _,public in states]
        out['closed_search_work']=dict(scope='additional closed-loop model decisions beyond the shared R5 encoder',
            compared_states=sum(int(len(q['queried_rows'])>1) for q in details),scenarios=8,
            total_counts={key:sum(q['work'][key] for q in details) for key in
                          ('root_branches','simulator_steps','logical_steps','beam_model_steps','total_model_steps')})
    if architecture=='forecast_actor':
        from agent.forecast_value import forecast_diagnostics
        policy=models[f'deep/r{number:02}'][0]
        stats=[forecast_diagnostics(public,policy.spec)[1] for _,public in states]
        out['forecast_work']=dict(scope='eight publicly generated futures plus the no-arrival comparison',
            sums={key:sum(row[key] for row in stats) for key in ('expanded_children','expert_completions','forced_starts')})
    atomic_json(STUDY/'profiles'/f'r{number:02}.json',out)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round',required=True,type=int)
    print(profile(p.parse_args().round))
