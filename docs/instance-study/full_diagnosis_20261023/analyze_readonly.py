"""Offline diagnostics only: never write an experiment file or call a simulator step."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import json, hashlib, gzip
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import numpy as np
import torch
from configs.experiment import RunSpec, environment_config
from result.provenance import source_hash
from result.acceptance import verify_job
from result.storage import digest, atomic_json, write_csv
from result.recording import records
from agent.model import Policy
from agent.observation import observe
from agent.ppo import categorical_kl

STUDY=ROOT/'result/instance_epochs/CS24-R1.3-K1.5-r1'
OUT=Path(__file__).parent

class NoSimulation:
    def charge(self): raise AssertionError('No new simulator steps allowed in this diagnostic')

def load(p): return torch.load(p,weights_only=False,map_location='cpu')
def avg(x): return float(np.mean(x)) if len(x) else None
def stats(x):
    a=np.asarray(x,float)
    return dict(n=len(a),mean=avg(a),min=float(a.min()) if len(a) else None,max=float(a.max()) if len(a) else None)

def main():
    from environment.accounting import install
    install(NoSimulation());torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    code=source_hash();specs=[RunSpec(**s) for s in json.loads((STUDY/'matrix.json').read_text())['jobs']]
    output=dict(time=datetime.now(timezone.utc).isoformat(),source_hash=code,runs=[],initialization=[],inputs={})
    for spec in specs:
        run=STUDY/'runs'/spec.name;verify_job(run,spec);state=load(run/'checkpoint_last.pt')
        output['inputs'][str((run/'checkpoint_last.pt').relative_to(ROOT))]=digest(run/'checkpoint_last.pt')
        history=state['history'];h=state['episode_history'];last=history[-1]
        assert all(torch.isfinite(v).all() for v in state['model'].values() if torch.is_floating_point(v))
        assert all(not isinstance(v,float) or np.isfinite(v) for r in history for v in r.values())
        assert state['episodes']==1500 and state['lost_upper_bound']==0
        labels=[json.loads(x) for x in (run/'scenario_labels.jsonl').read_text().splitlines()] if (run/'scenario_labels.jsonl').exists() else []
        usable=[l for l in labels if l['complete'] and l['winner']=='challenger' and l['reliability']>=.5]
        phases={}
        for name,lo,hi in [('early',0,200),('middle',600,1000),('late',1300,1500)]:
            rows=[x for x in history if lo<x['epoch']<=hi]
            phases[name]={k:avg([x[k] for x in rows if x.get(k) is not None]) for k in ['entropy','value_loss','ppo_gradient_norm','preference_gradient','kl','preference_kl','wait_probability_before_preference']}
            phases[name]['epoch_eta']=avg([x['eta'] for x in h if lo<x['epoch']<=hi])
        row=dict(method=spec.method,seed=spec.seed,epochs=state['epoch'],real=state['real_steps'],scenario=state['scenario_steps'],updates=len(history),
            phases=phases,last50=avg([x['eta'] for x in h[-50:]]),first50=avg([x['eta'] for x in h[:50]]),
            complete_labels=sum(x['complete'] for x in labels),failed_labels=sum(not x['complete'] for x in labels),
            label_winners=dict(Counter(x['winner'] for x in labels if x['complete'])),
            usable_labels=len(usable),usable_summary=[{k:l[k] for k in ['epoch','real_steps','mean','standard_error','reliability','k_used','actions','version']} for l in usable],
            accepted_preference_steps=sum(x.get('preference_steps',0) for x in history),label_reuses=last.get('label_reuses',0),
            max_usable_in_replay=max(x.get('usable_in_replay',0) for x in history),
            ppo_optimizer_steps=sum(x['effective_optimizer_steps'] for x in history),ppo_rejections=sum(x['rejected_updates'] for x in history),
            ppo_rollbacks=sum(x['rollout_rollback'] for x in history),preference_rejections=sum(x.get('preference_rejected',0) for x in history),
            last_real_rollout=last['real_steps']-(history[-2]['real_steps'] if len(history)>1 else 0),
            max_accepted_ppo_kl=max(x['kl'] for x in history),
            usable_two_samples=sum(x['k_used']==2 for x in usable))
        if labels:
            query_rows=list(records(run/'raw','queries'));future_rows=list(records(run/'raw','futures'))
            manifest=state['recorder'];futures={}
            for f in future_rows:futures.setdefault(f['query_id'],[]).append(len(f['products']))
            actual_inst=next(iter(manifest['instances'].values()))
            from data.benchmark import instance_by_id
            inst=instance_by_id(spec.config,ROOT/'data/instances/fixed2',spec.instance)
            qdetail=[];observations=[];chosen_labels=[]
            for q,l in zip(query_rows,labels):
                ps=load(run/'raw'/manifest['artifacts'][q['public_state']]['file'])
                qdetail.append(dict(query_id=q['query_id'],now=ps.now,known_orders=len(ps.status),last_actual_arrival=float(inst.arrival_times.max()),
                    synthetic_future_counts=futures.get(q['query_id'],[]),usable=l in usable,mean=l['mean'],reliability=l['reliability'],complete=l['complete']))
                observations.append(observe(ps));chosen_labels.append(l)
            assert len(query_rows)==len(labels)
            row['queries_after_actual_last_arrival']=sum(q['now']>=q['last_actual_arrival'] for q in qdetail)
            row['usable_queries_after_actual_last_arrival']=sum(q['usable'] and q['now']>=q['last_actual_arrival'] for q in qdetail)
            row['query_count']=len(qdetail)
            row['mean_synthetic_future_orders']=avg([n for q in qdetail for n in q['synthetic_future_counts']])
            atomic_json(OUT/f'{spec.name}_queries.json',qdetail)
            if spec.method=='full':
                policy=Policy(spec.config);policy.load_state_dict(state['model']);policy.eval()
                details=[]
                for start in range(0,len(observations),32):
                    obs=observations[start:start+32];batch=policy.batch(obs)
                    with torch.no_grad():out=policy(batch,details=True)
                    for j,o in enumerate(obs):
                        a,b=map(int,(batch.offsets[j],batch.offsets[j+1]));z=out.logits[a:b];base=out.base_logits[a:b]
                        wait=np.flatnonzero(o.candidate[:,0]<0);cnt=np.bincount(o.contender_action,minlength=b-a)
                        details.append(dict(base_greedy=int(base.argmax()),full_greedy=int(z.argmax()),correction_abs_max=float(out.correction[a:b].abs().max()),
                            base_span=float(base.max()-base.min()),gate_mean=float(out.gates[a:b].mean()),
                            corrected_actions=int(np.sum(cnt>0)),actions=b-a,
                            wait_p=float(out.logp[a+int(wait[0])].exp()) if len(wait) else None,
                            base_wait_p=float(torch.softmax(base,0)[int(wait[0])]) if len(wait) else None))
                row['residual_on_query_states']=dict(states=len(details),argmax_changed=sum(x['base_greedy']!=x['full_greedy'] for x in details),
                    correction=stats([x['correction_abs_max'] for x in details]),base_span=stats([x['base_span'] for x in details]),
                    gate=stats([x['gate_mean'] for x in details]),
                    wait_probability=stats([x['wait_p'] for x in details if x['wait_p'] is not None]),
                    base_wait_probability=stats([x['base_wait_p'] for x in details if x['base_wait_p'] is not None]))
                atomic_json(OUT/f'{spec.name}_residual.json',details)
        output['runs'].append(row)
        print(json.dumps({k:row[k] for k in ['method','seed','last50','usable_labels','accepted_preference_steps','label_reuses','ppo_optimizer_steps','ppo_rollbacks']}),flush=True)
        del state
    for seed in (1,2,3):
        initial={}
        for method in ('full','no_graph','no_scenario'):
            run=STUDY/'runs'/f'{method}_CS24-R1.3-K1.5-r1_s{seed}'
            initial[method]=load(run/'checkpoint_initialization.pt')
        demo=load(STUDY/'runs'/f'full_CS24-R1.3-K1.5-r1_s{seed}'/'demonstrations.pt')
        unique={}
        for obs,act in zip(demo.observations,demo.actions):
            key=hashlib.sha256(b''.join(np.ascontiguousarray(getattr(obs,k)).tobytes() for k in ('order','operation','machine','candidate_features','extra'))).hexdigest()
            unique[key]=(obs,act)
        obs=[x[0] for x in unique.values()];actions=[x[1] for x in unique.values()]
        policy=Policy(initial['full']['cfg']);policy.load_state_dict(initial['full']['model']);b=policy.batch(obs)
        with torch.no_grad():out=policy(b)
        ix=b.offsets[:-1]+torch.tensor(actions)
        basekeys=initial['no_graph']['model'].keys()
        same={m:all(torch.equal(initial['full']['model'][k],initial[m]['model'][k]) for k in basekeys) for m in ('no_graph','no_scenario')}
        output['initialization'].append(dict(seed=seed,demonstration_steps=demo.steps,unique_demonstration_states=len(unique),
            teacher_probability=stats(out.logp[ix].exp().tolist()),entropy=stats(out.entropy.tolist()),
            common_parameters_bitwise_equal=same))
    assert source_hash()==code
    for p,h in output['inputs'].items():assert digest(ROOT/p)==h
    output['all_18_verified']=True;output['simulator_steps']=0
    atomic_json(OUT/'analysis.json',output)
    print('Wrote',OUT/'analysis.json',flush=True)

if __name__=='__main__':main()
