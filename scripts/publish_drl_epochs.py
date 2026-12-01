"""Package verified epoch and evaluation evidence and pickle-free deployment weights."""
import argparse
from pathlib import Path
import shutil
import time

from _bootstrap import ROOT
import numpy as np
import torch

from agent.deployment import load_deployed
from drl_evaluation_snapshot import save_snapshot, verify_snapshot
from drl_uncertainty import export as export_uncertainty
from configs.experiment import config, environment_config
from evaluate_drl_epochs import artifact, cases, deep_entries, evaluated, load, roster, selection
from plot_drl_epochs import learning_contribution, plot, paired_comparisons
from report_drl_epochs import report, verified_history
from result.provenance import runtime_info
from result.storage import atomic_json, digest, read_csv, state_hash, write_csv
import run_redesign_pilot as old
from train_drl_epochs import PROTOCOL, STUDY, read, round_path


def release_weights(number, dest, panel):
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    selected = selection(panel)
    meta = read(round_path(number)/'freeze.json')
    for e in deep_entries(number):
        policy, _ = load(e)
        file = dest/f'seed{e.seed}.npz'
        tensors = policy.state_dict()
        np.savez_compressed(file, **{name:v.detach().cpu().numpy() for name,v in tensors.items()})
        files[str(e.seed)] = dict(sha256=digest(file), network_sha256=state_hash(tensors),
                                  checkpoint_sha256=selected['finals'][e.seed-1])
    atomic_json(dest/'manifest.json', dict(format=1, round=number, epoch=1500, default_seed=1, spec=meta['spec'],
                weights=files, protocol=digest(PROTOCOL), selection=digest(STUDY/'selections'/f'{panel}.json')))
    for e in deep_entries(number):
        policy = load_deployed(e.seed, dest)
        expected = evaluated(1, e)
        for (r, inst), row in zip(cases(1), expected, strict=True):
            if r['cell'] not in (-1, 0):
                continue
            value, _ = old.episode(policy, 'design', inst, environment_config(config()))
            if value['trace_sha'] != row['trace_sha'] or value['completed'] != row['completed']:
                raise ValueError('Deployment action sequence differs from the evaluated checkpoint')


def archive_failure(panel,figures=True):
    selected=selection(panel);number=selected['round'];source=STUDY/'reports'/str(panel)
    verdict=read(source/'verdict.json')
    if (verdict['passed'] or number!=verdict['round'] or verdict['selection']!=digest(STUDY/'selections'/f'{panel}.json')
            or any(digest(source/name)!=h for name,h in verdict['files'].items())):
        raise ValueError('Expected an intact unsuccessful confirmation')
    history=PROTOCOL.parent/'evidence/previous_confirmations'/str(panel)
    history.mkdir(parents=True,exist_ok=True)
    for name in ('verdict.json','confirmation_seed_effects.csv',f'panel_{panel}_effects.csv',f'panel_{panel}_scores.csv',f'panel_{panel}_cells.csv'):
        shutil.copyfile(source/name,history/name)
    shutil.copyfile(STUDY/'selections'/f'{panel}.json',history/'selection.json')
    shutil.copyfile(STUDY/'panels'/str(panel)/'manifest.json',history/'confirmation_cases.json')
    if selected.get('evaluation_sources'):
        snapshot = round_path(number)/'evaluation_source.zip'
        save_snapshot(ROOT, snapshot, selected['evaluation_sources'])
        shutil.copyfile(snapshot, history/snapshot.name)
    if figures:
        plot([number],history/'curves')
        effects=history/f'panel_{panel}_effects.csv'
        paired_comparisons(effects,history/f'panel_{panel}_cells.csv',number,history/'curves/confirmation.png')
        learning_contribution(effects,history/'confirmation_seed_effects.csv',history/'curves/learning_contribution.png')
        export_uncertainty(history,panel,number)
    return history


def verified_negative_archive(panel):
    """Read an earlier failed decision under its original executable sources and weights."""
    history = PROTOCOL.parent/'evidence/previous_confirmations'/str(panel)
    if not history.is_dir():
        history = archive_failure(panel, figures=False)
    source = STUDY/'reports'/str(panel)
    frozen = STUDY/'selections'/f'{panel}.json'
    cases_file = STUDY/'panels'/str(panel)/'manifest.json'
    verdict = read(history/'verdict.json')
    chosen = read(history/'selection.json')
    number = chosen['round']
    if (chosen['panel'] != panel or verdict['panel'] != panel or verdict['round'] != number or verdict['passed']
            or verdict['selection'] != digest(frozen) or digest(history/'selection.json') != verdict['selection']
            or digest(history/'verdict.json') != digest(source/'verdict.json')
            or digest(history/'confirmation_cases.json') != digest(cases_file)
            or chosen['finals'] != [artifact(e) for e in deep_entries(number)]):
        raise ValueError(f'Historical decision, case set or weights changed for panel {panel}')
    protocols = {'protocol': PROTOCOL.name, 'mechanism_protocol': 'mechanism-check.md',
                 'intervention_protocol': 'closed-return-check.md', 'attainable_protocol': 'attainable-return-check.md',
                 'query_protocol': 'query-intervention-check.md', 'tree_protocol': 'population-tree-check.md',
                 'credit_protocol': 'return-credit-check.md','graph_protocol':'experience-graph-check.md',
                 'price_protocol':'resource-price-check.md','option_q_protocol':'option-q-check.md'}
    if (not {'protocol','mechanism_protocol'} <= chosen.keys()
            or any(chosen[k] != digest(PROTOCOL.with_name(name)) for k,name in protocols.items() if k in chosen)):
        raise ValueError(f'The historical protocol changed for panel {panel}')
    for name in ('confirmation_seed_effects.csv', f'panel_{panel}_effects.csv', f'panel_{panel}_scores.csv', f'panel_{panel}_cells.csv'):
        if digest(history/name) != verdict['files'][name]:
            raise ValueError(f'Historical paired evidence changed for panel {panel}')
    case_rows = read(cases_file)
    if len(case_rows) != 54 or len({r['case'] for r in case_rows}) != 54 or any(
            digest(cases_file.parent/r['file']) != r['sha'] for r in case_rows):
        raise ValueError(f'Historical physical instances changed for panel {panel}')
    if chosen.get('evaluation_sources'):
        verify_snapshot(history/'evaluation_source.zip', chosen['evaluation_sources'])
    return chosen


def publish_confirmations(panel,evidence):
    attempts=[]
    for index in range(201,panel+1):
        record=selection(index) if index==panel else verified_negative_archive(index)
        source=STUDY/'reports'/str(index)
        verdict=read(source/'verdict.json')
        if verdict['round']!=record['round'] or verdict['passed']!=(index==panel):
            raise ValueError(f'Unexpected confirmation sequence on panel {index}')
        manifest=STUDY/'panels'/str(index)/'manifest.json'
        if len(read(manifest))!=54 or verdict['selection']!=digest(STUDY/'selections'/f'{index}.json'):
            raise ValueError(f'Unverified panel selection: {index}')
        if any(digest(source/name)!=h for name,h in verdict['files'].items()):
            raise ValueError(f'Paired evidence changed for panel {index}')
        attempts.append(dict(panel=index,round=record['round'],cases=54,passed=verdict['passed'],
                             passed_external=verdict['external_passed'],passed_learning=verdict['learned_gain_passed'],
                             selected_eta=verdict['selected']['eta'],strongest_external_eta=verdict['strongest']['eta'],
                             frozen_at=record['utc'],selected_weights=record['finals'],case_manifest_sha256=digest(manifest)))
    atomic_json(evidence/'confirmation_history.json',attempts)


def tree_training_work(entries, destination):
    """Keep real epochs, generated-shop interventions and internal planner work in their own units."""
    assets = ROOT / 'configs/drl_rounds/assets'
    demand = read(assets / 'causal_six_population.json')
    first = read(assets / 'r11_paired_returns.json')
    second = read(assets / 'r12_tree_returns.json')
    shared = dict(
        demand_prior_fit_shops=demand['training_shops'],
        first_adviser=dict(fit_shops=first['fit_shops'], tune_shops=first['tuning_shops'],
            paired_actions=first['rows'], main_steps=sum(s['trajectory_steps'] for s in first['shops']),
            paired_branch_steps=first['additional_realized_branch_steps']),
        second_adviser=dict(fit_shops=second['fit_shops'], tune_shops=second['tuning_shops'],
            paired_actions=second['rows'], main_steps=second['real_main_steps'],
            paired_branch_steps=second['real_branch_steps'],
            metered_native_backup_steps=sum(s['native_backup_steps'] for s in second['shops'])))
    per_seed = []
    for e in entries:
        seal = read(e.run / 'complete.json')
        population = read(e.run / 'training_population.json')
        batches = [read(f) for f in sorted((e.run / 'batches').glob('*.json'))]
        last = batches[-1]['update']
        fit = population['first_adviser']['optimizer_steps'] + population['second_adviser']['optimizer_steps']
        recoveries = [read(f) for f in sorted(e.run.glob('recovery_at_*.json'))]
        if (last['epoch'], last['steps'], last['extra_whole_shop_steps']) != (seal['epoch'], seal['steps'], seal['imagined_steps']):
            raise ValueError('Training resource counters differ from sealed epoch records')
        per_seed.append(dict(seed=e.seed, complete_fixed_epochs=last['epoch'], fixed_step_calls=last['steps'],
            generated_training_shops=len(population['shops']), generated_step_calls=last['extra_whole_shop_steps'],
            generated_paired_interventions=sum(b['challenge'] is not None for b in batches),
            measured_portfolio_proposals=sum(p['portfolio'] is not None for b in batches for p in b['proposals']),
            reused_whole_shop_paths=last['unchanged_population_paths'], committed_metered_native_steps=last['native_steps'],
            recorded_recovery_epochs=[r['epoch'] for r in recoveries],
            recovery_portfolio_steps=sum(r['portfolio_replay_steps'] for r in recoveries),
            repeated_prefit_steps_on_recorded_recoveries=fit*len(recoveries),
            committed_return_prefit_optimizer_steps=fit, online_actor_critic_optimizer_steps=seal['optimizer_steps']-fit))
    result = dict(shared_pretraining=shared, seed_runs=per_seed,
        units='Step calls advance a real SchedulingEnv. Native counts cover the instrumented event searches only. '
              'Reused whole-shop paths have matching deployed actions. Recovery work counts distinct recorded checkpoint epochs. '
              'The physical verification of evidence is separate.')
    atomic_json(destination, result)
    return result


def publish(panel):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    sel = selection(panel); number = sel['round']
    verdict = report(panel)
    if not verdict['passed']:
        raise ValueError('This candidate has not passed the declared stopping rule')
    dest = PROTOCOL.parent
    evidence = dest/'evidence'; evidence.mkdir(exist_ok=True)
    src = STUDY/'reports'/str(panel)
    for p in (*src.glob('*.csv'), src/'verdict.json'):
        shutil.copyfile(p, evidence/p.name)
    export_uncertainty(evidence,panel,number)
    shutil.copyfile(STUDY/'selections'/f'{panel}.json', evidence/'selection.json')
    if sel.get('evaluation_sources'):
        snapshot = round_path(number)/'evaluation_source.zip'
        save_snapshot(ROOT, snapshot, sel['evaluation_sources'])
        shutil.copyfile(snapshot, evidence/snapshot.name)
    shutil.copyfile(STUDY/'panels'/str(panel)/'manifest.json', evidence/'confirmation_cases.json')
    atomic_json(evidence/'development_cases.json',[metadata for metadata,_ in cases(1)])
    shutil.copyfile(STUDY/'oracle/cs24_reachability.json', evidence/'cs24_reachability.json')
    publish_confirmations(panel,evidence)
    suite='final' if (STUDY/'qa'/f'final_tests_r{number}.xml').is_file() else 'clean'
    for name,source in [('inference_profile.json',STUDY/'profiles'/f'r{number:02}.json'),
                        ('regression.xml',STUDY/'qa'/f'{suite}_tests_r{number}.xml'),
                        ('tested_sources.json',STUDY/'qa'/f'{suite}_inputs_r{number}.json'),
                        ('regression_command.json',STUDY/'qa'/f'final_test_command_r{number}.json'),
                        ('beam_development.json',STUDY/'qa/beam_prototype_r05_v1.json'),
                        ('demand_development.json',STUDY/'qa/r05_multifidelity_development.json'),
                        ('option_development.json',STUDY/'qa/option_prototype_r07_v1.json'),
                        ('paired_development.json',STUDY/'qa/prospective_mf_diagnostic.json'),
                        ('paired_cost_check.json',STUDY/'qa/paired_module_p1_case_checks.json'),
                        ('closed_teacher_quality.json',STUDY/'qa/closed_loop_lab/synthetic_quality_v1.json'),
                        ('closed_teacher_source.json',STUDY/'qa/closed_loop_lab/synthetic_teacher_v1.json'),
                        ('closed_branch_audit.json',STUDY/'qa/closed_loop_lab/benchmark_native.json'),
                        ('attainable_training_corpus.json',ROOT/'configs/drl_rounds/assets/r10_forecast_train.json' if number>=10 else None),
                        ('attainable_development.json',STUDY/'qa/information_relaxation_lab/neutral_summary.json' if number>=10 else None),
                        ('attainable_data_reconstruction.json',STUDY/'qa/next_model_lab/forecast_asset_replay.json' if number>=10 else None),
                        ('attainable_input_independence.json',STUDY/'qa/next_model_lab/forecast_selection_quality.json' if number>=10 else None),
                        ('paired_intervention_corpus.json',ROOT/'configs/drl_rounds/assets/r11_paired_returns.json' if number>=11 else None),
                        ('regenerated_intervention_corpus.json',STUDY/'qa/regenerated_query_corpus/r11_paired_returns.json' if number>=11 else None),
                        ('two_adviser_training_returns.json',ROOT/'configs/drl_rounds/assets/r12_tree_returns.json' if number>=12 else None),
                        ('paired_action_replay.json',STUDY/'qa/tree_corpus_audit/audit.json' if number>=12 else None),
                        ('two_batch_recovery.json',STUDY/'qa/tree_integration/verified.json' if number==12 else None),
                        ('independent_training_pipeline.json',STUDY/'qa/forecast_integration_final/integration.json' if number==10 else None),
                        ('concurrent_training.json',STUDY/'qa'/f'concurrent_r{number:02}.json'),
                        ('large_shop_public_inference.json',STUDY/'qa'/f'large_public_r{number:02}_s1.json'),
                        ('replay_resources.json',STUDY/'qa'/f'resource_r{number:02}.json'),
                        ('training_restart.json',STUDY/'qa'/f'restart_r{number:02}_seed1'/'audit.json'),
                        ('training_restart_seed2.json',STUDY/'qa'/f'restart_r{number:02}_seed2'/'audit.json')]:
        if source is not None and source.is_file():
            shutil.copyfile(source,evidence/name)
    from attribute_drl_dispatch import evidence_directory
    for tested_panel in (1,panel):
        for view in ('prior_only','attainable_only','transfer_only','cohort_only','actor_only'):
            name=f'r{number:02}_p{tested_panel}_{view}.json'
            src_attribution=evidence_directory()/name
            if src_attribution.exists():
                destination=evidence/'dispatch_attribution'
                destination.mkdir(exist_ok=True)
                shutil.copyfile(src_attribution,destination/name)
    (dest/'freezes').mkdir(exist_ok=True)
    from audit_drl_training_trajectories import audit as replay_training, audit_all
    atomic_json(evidence/'complete_training_replays.json',[replay_training(number,s) for s in (1,2,3)])
    jobs = [];changes=[]
    for n in sel['rounds']:
        shutil.copyfile(round_path(n)/'freeze.json', dest/'freezes'/f'r{n:02}.json')
        for e in deep_entries(n):
            epochs, updates = verified_history(e, physical=True)
            seal = read(e.run/'complete.json')
            rows = evaluated(1,e); dev = [r['eta'] for r in rows if r['cell']>=0]
            initial=torch.load(e.run/'checkpoint_initial.pt',weights_only=False,map_location='cpu')['model']
            final=torch.load(e.run/'checkpoint_final.pt',weights_only=False,map_location='cpu')['model']
            for module in sorted({name.split('.')[0] for name in final}):
                keys=[key for key in final if key.split('.')[0]==module]
                delta=[(final[key]-initial[key]).double().flatten() for key in keys]
                vector=torch.cat(delta)
                changes.append(dict(round=n,seed=e.seed,module=module,parameters=vector.numel(),
                                    changed=int(vector.count_nonzero()),delta_l2=float(vector.norm())))
            row = dict(round=n,seed=e.seed,epochs=len(epochs),real_steps=seal['steps'],
                       imagined_steps=seal.get('imagined_steps',0),updates=len(updates),
                       optimizer_steps=seal['optimizer_steps'],seconds=seal['seconds'],first100=np.mean([float(r['eta']) for r in epochs[:100]]),
                       last100=np.mean([float(r['eta']) for r in epochs[-100:]]),best_orders=max(int(r['completed']) for r in epochs),
                       imagined_full_episodes=sum(int(r.get('model_episodes',0) or 0) for r in updates),
                       auxiliary_paired_branches=sum(int(r.get('matched_terminal_branches',0) or 0) for r in updates),
                       paired_queries=sum(int(r.get('queries',0) or 0) for r in updates),
                       nonzero_paired_queries=sum(int(r.get('nonzero_pairs',0) or 0) for r in updates),
                       extra_teacher_internal_steps=sum(int(r.get('teacher_planning_steps',0) or 0) for r in updates),
                       offline_training_queries=sum(int(r.get('offline_queries',0) or 0) for r in updates),
                       fixed_paired_probes=sum(int(r.get('real_paired_probes',0) or 0) for r in updates),
                       model_paired_probes=sum(int(r.get('model_paired_probes',0) or 0) for r in updates),
                       posterior_updates=sum(int(r.get('posterior_updates',0) or 0) for r in updates),
                       retained_weights_changed=state_hash(initial)!=state_hash(final),
                       real_prefix_steps=sum(int(r.get('replayed_real_steps',0) or 0) for r in updates),
                       final_greedy_cs24=next(r['completed'] for r in rows if r['cell']<0),dev_eta=np.mean(dev),
                       manifest_sha=digest(e.run/'complete.json'),final_checkpoint=seal['files']['checkpoint_final.pt'])
            jobs.append(row)
    write_csv(evidence/'training_jobs.csv', jobs)
    write_csv(evidence/'weight_changes.csv',changes)
    from verify_drl_release import verify_replay_totals
    ledger = audit_all(number)
    verify_replay_totals(ledger, jobs, read(round_path(number)/'freeze.json')['training_case'])
    atomic_json(evidence/'engineering/all_executed_training_replays.json', ledger)
    architecture=read(round_path(number)/'freeze.json')['spec'].get('architecture')
    if architecture=='query_actor':
        interventions=[];proposals=[];calibration=[]
        for e in deep_entries(number):
            calibration.append(dict(seed=e.seed,**read(e.run/'paired_calibration.json')))
            for f in sorted((e.run/'batches').glob('*.json')):
                part=read(f)
                interventions.extend(dict(seed=e.seed,batch=int(f.stem),**pair) for pair in part['paired'])
                proposals.extend(dict(seed=e.seed,batch=int(f.stem),**proposal) for proposal in part['proposals'])
        write_csv(evidence/'paired_dispatch_interventions.csv',interventions)
        atomic_json(evidence/'return_verified_proposals.json',proposals)
        atomic_json(evidence/'return_head_calibration.json',calibration)
    if architecture=='population_tree':
        tree_training_work(deep_entries(number),evidence/'training_compute.json')
        populations=[];history=[];interventions=[];processes=[]
        for e in deep_entries(number):
            populations.append(dict(seed=e.seed,**read(e.run/'training_population.json')))
            processes.append(read(e.run/'resource_final.json'))
            for f in sorted((e.run/'batches').glob('*.json')):
                part=read(f);batch=int(f.stem)
                if part['challenge'] is not None:interventions.append(dict(seed=e.seed,batch=batch,**part['challenge']))
                for record in part['proposals']:
                    history.append(dict(seed=e.seed,batch=batch,**record))
        atomic_json(evidence/'generated_training_portfolios.json',populations)
        atomic_json(evidence/'return_verified_proposals.json',history)
        write_csv(evidence/'paired_generated_interventions.csv',interventions)
        common=max(0.,min(p['sealed_at'] for p in processes)-max(p['process_started'] for p in processes))
        atomic_json(evidence/'training_process_resources.json',dict(processes=processes,common_execution_seconds=common,
            separate_pids=len({p['pid'] for p in processes})))
    if architecture=='reference_advantage':
        from summarize_order_return import export as export_order_returns
        order_evidence=export_order_returns(number,dest/'curves',physical=True)
        atomic_json(evidence/'training_compute.json',order_evidence)
        processes=[read(entry.run/'resource_final.json') for entry in deep_entries(number)]
        atomic_json(evidence/'training_process_resources.json',dict(
            processes=processes,separate_pids=len({p['pid'] for p in processes}),
            common_execution_seconds=max(0.,min(p['sealed_at'] for p in processes)-max(p['process_started'] for p in processes))))
    if architecture in ('option_iteration','paired_policy','intervention_actor','forecast_actor'):
        if architecture=='forecast_actor':
            from forecast_learning import TrainingPortfolio
        elif architecture=='intervention_actor':
            from intervention_learning import TrainingPortfolio
        elif architecture=='paired_policy':
            from paired_rollout_learning import TrainingPortfolio
        else:
            from train_option_iteration import TrainingPortfolio
        portfolios=[];proposals=[];forecast_evidence=[]
        for e in deep_entries(number):
            policy,_=load(e);bank=TrainingPortfolio(e.seed,policy.spec,environment_config(config()))
            evidence_bank=read(e.run/'model_portfolio.json')
            bank.initial_reference()
            if not np.allclose(bank.reference,evidence_bank['search_returns'],atol=1e-12,rtol=0):
                raise ValueError('Training portfolio reference returns changed')
            initial_portfolio=None
            for f in sorted((e.run/'batches').glob('*.json')):
                part=read(f)
                for row in part['proposals']:
                    last=row['incumbent']
                    if row['role']=='initial_greedy' or (initial_portfolio is None and row['incumbent']['model'] is not None):
                        initial_portfolio=last['model']
                    proposals.append(dict(seed=e.seed,batch=f.stem,role=row['role'],observed_orders=row['anchor'],
                        accepted=row['accepted'],reason=row['reason'],retained_orders=last['anchor'],
                        model_eta=None if last['model'] is None else np.mean(last['model']),
                        projection_cost=row.get('projection',{}).get('objective'),constraints=row.get('projection',{}).get('constraints'),
                        network_sha=row['network_sha']))
                    if architecture=='forecast_actor':
                        forecast_evidence.append(dict(seed=e.seed,batch=f.stem,role=row['role'],accepted=row['accepted'],
                            reason=row['reason'],completed=row['anchor'],projection=row['projection'],
                            candidate_sha=row['candidate_sha'],retained_sha=row['network_sha'],comparison=row['comparison']))
            scores,_=bank.returns(policy,range(len(bank.cases)))
            if any(abs(last['model'][i]-v)>1e-12 for i,v in scores.items()):
                raise ValueError('Retained model portfolio returns do not reproduce')
            if architecture=='intervention_actor' and abs(bank.frequency(policy)-last['frequency'])>1e-7:
                raise ValueError('The retained intervention frequency does not reproduce')
            if initial_portfolio is None:
                raise ValueError('Missing initial on-policy synthetic portfolio scores')
            bank_record=dict(seed=e.seed,**evidence_bank,initial_policy_returns=initial_portfolio,retained_returns=last['model'])
            if architecture=='forecast_actor':
                initial_policy,_=load(deep_entries(number,'initial')[e.seed-1])
                scores,_=bank.returns(initial_policy,range(len(bank.cases)))
                bank_record['first_fixed_representation_returns']=initial_portfolio
                bank_record['initial_policy_returns']=[scores[i] for i in range(len(bank.cases))]
            portfolios.append(bank_record)
        write_csv(evidence/'policy_updates.csv',proposals)
        atomic_json(evidence/'training_worlds.json',portfolios)
        if forecast_evidence:atomic_json(evidence/'return_verified_proposals.json',forecast_evidence)
    control_jobs = []
    for e in roster():
        if e.family!='fixed':
            continue
        st=read(e.run/'status.json'); seal=read(e.run/'completion_manifest.json')
        if st['epochs']!=1500 or digest(e.run/'epochs.json')!=seal['files']['epochs.json']:
            raise ValueError(f'Control training history changed: {e.run}')
        control_jobs.append(dict(method=e.method,seed=e.seed,epochs=st['epochs'],real_steps=st['real'],
                                 scenario_steps=st['scenario'],demonstration_steps=st['demonstration'],
                                 seconds=st['seconds'],checkpoint_sha=seal['files'][e.spec.final_checkpoint],
                                 evidence=digest(e.run/'completion_manifest.json')))
    write_csv(evidence/'fixed_control_jobs.csv',control_jobs)
    plot(sel['rounds'], dest/'curves')
    from plot_drl_training_comparison import CONTROL_FILE, comparison, pack_controls
    if not CONTROL_FILE.exists():
        pack_controls()
    comparison(number, dest/'curves', verified_controls={
        (j['method'], j['seed']): j['checkpoint_sha'] for j in control_jobs})
    paired_comparisons(evidence/f'panel_{panel}_effects.csv',evidence/f'panel_{panel}_cells.csv',number,
                       dest/'curves/confirmation.png')
    learning_contribution(evidence/f'panel_{panel}_effects.csv',evidence/'confirmation_seed_effects.csv',
                          dest/'curves/learning_contribution.png')
    release_weights(number, dest/'weights', panel)
    files = sorted(p for folder in ('curves','weights','freezes','evidence') for p in (dest/folder).rglob('*')
                   if p.is_file() and p.name!='release_manifest.json')
    atomic_json(dest/'release_manifest.json',dict(panel=panel,round=number,runtime=runtime_info(),
                created_unix=time.time(),files={p.relative_to(dest).as_posix():digest(p) for p in files}))
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',type=int,required=True)
    p.add_argument('--archive-failure',action='store_true',help='Preserve a negative study with its original evaluation and curves')
    args=p.parse_args()
    print(archive_failure(args.panel) if args.archive_failure else publish(args.panel))
