"""Forward/gradient probes on private model copies; zero simulator interactions."""
from analyze_readonly import *
from agent.learning import preference_update
from environment.accounting import install

def main():
    install(NoSimulation());torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    original=source_hash();results=[]
    for seed in (1,2,3):
        run=STUDY/'runs'/f'full_CS24-R1.3-K1.5-r1_s{seed}';cp=run/'checkpoint_last.pt';checksum=digest(cp)
        state=load(cp);c=state['cfg'];policy=Policy(c);policy.load_state_dict(state['model']);policy.eval()
        queries=list(records(run/'raw','queries'));art=state['recorder']['artifacts']
        observations=[observe(load(run/'raw'/art[q['public_state']]['file'])) for q in queries]
        panel=observations[-64:];batch=policy.batch(panel)
        with torch.no_grad():old=policy(batch);old_lp=old.logp.clone();old_value=old.value.clone()
        maximum=0.
        with torch.no_grad():
            for j in (0,len(panel)//2,len(panel)-1):
                single=policy(policy.batch([panel[j]]));a,b=map(int,(batch.offsets[j],batch.offsets[j+1]))
                maximum=max(maximum,float((old.logp[a:b]-single.logp).abs().max()))
        # Probe gradient connectivity with a legal alternative action, without changing weights.
        chosen=[]
        for a,b in zip(batch.offsets[:-1],batch.offsets[1:]):
            a,b=int(a),int(b);chosen.append(a+(int(old.logp[a:b].argmax())+1)%(b-a))
        loss=-policy(batch).logp[chosen].mean();policy.zero_grad();loss.backward()
        gradient={}
        for prefix in ('contender','correction','correction_norm','delta','gate'):
            gradient[prefix]=float(sum(float(p.grad.square().sum()) for n,p in policy.named_parameters() if n.split('.')[0]==prefix and p.grad is not None)**.5)
        # Four ordinary preference steps on a private copy, using the saved Adam state.
        # This is a forward-looking guard diagnostic, NOT a reconstruction of a historical training update.
        optimizer=torch.optim.Adam(policy.parameters(),lr=c['training']['learning_rate']);optimizer.load_state_dict(state['optimizer'])
        rng=np.random.default_rng();rng.bit_generator.state=state['update_rng']
        replay=deepcopy(state['preferences']);version=state['frozen_version'];pool=replay.usable(c['scenario']['reliability_threshold'])
        pool_batch=policy.batch([o for o,l in pool]) if pool else None
        with torch.no_grad():
            pool_before=policy(pool_batch).logp.clone() if pool else None
        metrics=preference_update(policy,optimizer,replay,c,rng,version)
        with torch.no_grad():
            after=policy(batch)
            kl=float(categorical_kl(old_lp,after.logp,batch.offsets))
            critic_drift=float((after.value-old_value).abs().max())
            pool_kl=float(categorical_kl(pool_before,policy(pool_batch).logp,pool_batch.offsets)) if pool else None
            flip=sum(int(old_lp[int(a):int(b)].argmax())!=int(after.logp[int(a):int(b)].argmax()) for a,b in zip(batch.offsets[:-1],batch.offsets[1:]))
        row=dict(seed=seed,batch_single_max_logp_error=maximum,correction_gradients=gradient,
            extra_preference_probe=dict(**metrics,pool_cumulative_kl=pool_kl,archived_query_panel_kl=kl,greedy_flips=flip,
                panel_states=len(panel),max_value_drift=critic_drift,scope='One extra update on a disposable copy; not historical causal evidence'))
        # In epoch-mode scenario_labels.epoch is actually optimization update; translate with actual records.
        labels=[json.loads(x) for x in (run/'scenario_labels.jsonl').read_text().splitlines()]
        first=next(l for l in labels if l['complete'] and l['winner']=='challenger' and l['reliability']>=.5)
        row['first_usable_label']=dict(recorded_epoch=first['epoch'],real_steps=first['real_steps'],
            actually_completed_epochs=sum(e['real_steps']<=first['real_steps'] for e in state['episode_history']))
        ns=load(STUDY/'runs'/f'no_scenario_CS24-R1.3-K1.5-r1_s{seed}'/'checkpoint_last.pt')
        pairs=list(zip(state['history'],ns['history']));keys=('real_steps','epoch','entropy','value_loss','kl','epoch_episode_eta')
        equal_prefix=0
        for a,b in pairs:
            if not all(a[k]==b[k] for k in keys):break
            equal_prefix+=1
        row['full_no_scenario_identical_update_prefix']=equal_prefix
        row['first_preference_update']=next((h['update'] for h in state['history'] if h.get('preference_steps')),None)
        assert digest(cp)==checksum
        results.append(row);print(json.dumps(row),flush=True)
    assert source_hash()==original
    atomic_json(OUT/'probes.json',dict(source_hash=original,simulator_steps=0,runs=results))

if __name__=='__main__':main()
