"""Frozen formal DAG; stage commands are resumable and require no path arguments."""
from contextlib import redirect_stdout, redirect_stderr, nullcontext
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
import torch
from configs.experiment import ROOT,config,matrix,identity,resolve_teacher,STUDIES
from data.benchmark import prepare,design,cells
from result.storage import atomic_json,digest,object_hash,run_lock,disk_check,write_csv
from result.provenance import source_hash,evaluation_hash,hash_files,runtime_info


def smoke_identity():
    return object_hash(dict(training=source_hash(),evaluation=evaluation_hash(),
        engineering=hash_files([*sorted((ROOT/'scripts').glob('*.py')),*sorted((ROOT/'tests').glob('*.py')),
            *sorted((ROOT/'result').glob('*.py')),ROOT/'configs/experiment.yaml',ROOT/'requirements.txt'])))


def paths(micro=False,jobs=1,study='formal'):
    """Result root and fixed-data root of a study (formal, pilot) or of the engineering smoke."""
    if study not in STUDIES:raise ValueError(f'unknown study: {study}')
    if not micro:
        c=config();roots=dict(formal=c['experiment']['root'],pilot=c['pilot']['root'],instance=c['instance_study']['root'])
        return ROOT/roots[study],ROOT/c['experiment']['data']
    from result.acceptance import runtime_key
    runtime=runtime_info();runtime['torch_threads']=config()['runtime']['threads']
    root=ROOT/'result/engineering'/smoke_identity()[:12]/object_hash(runtime_key(runtime))[:8]/f'jobs_{jobs}'
    return (root/'instance_study' if study=='instance' else root),ROOT/'data/instances/smoke'


def prepare_study(c,root,data,specs):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);dataset=prepare(c,data)
    value=dict(format='study-freeze-2',training_source=source_hash(),
        jobs=[dict(name=s.name,method=s.method,seed=s.seed,budget=s.budget,epochs=s.epochs,group=s.group,
                   config_identity=identity(s.config)) for s in specs],data=dataset['fingerprint'])
    p=root/'freeze.json'
    if p.exists() and json.loads(p.read_text())!=value:
        if list((root/'runs').glob('*/checkpoint_*.pt')):raise ValueError('Frozen training configuration/source/data changed')
    atomic_json(p,value);atomic_json(root/'matrix.json',dict(jobs=[s.record() for s in specs],total=None if any(s.epochs is not None for s in specs) else sum(s.budget for s in specs),total_epochs=sum(s.epochs or 0 for s in specs),formal=c['purpose']=='formal'))
    write_csv(root/'run_manifest.csv',[dict(run=s.name,method=s.method,group=s.group,seed=s.seed,budget=s.budget,epochs=s.epochs,
        config_identity=identity(s.config),output=f'runs/{s.name}') for s in specs])
    return dataset


_STOP = None


def initialize_worker(stop):
    global _STOP
    _STOP = stop


def worker(spec,root,data):
    from result.engineering import counted
    context=counted(f'worker:{spec.name}') if spec.config['purpose']=='engineering-smoke' else nullcontext()
    with context:
        return _worker(spec,root,data)


def _worker(spec,root,data):
    from agent.training import train
    from result.recording import verify
    from result.acceptance import seal_job, verify_job
    threads=spec.config['runtime']['threads']
    os.environ['OMP_NUM_THREADS']=str(threads);os.environ['MKL_NUM_THREADS']=str(threads);torch.set_num_threads(threads)
    run=Path(root)/'runs'/spec.name
    with run_lock(run):
        final=run/spec.final_checkpoint;status=run/'status.json'
        if status.exists() and json.loads(status.read_text()).get('status')=='complete':
            verify_job(run,spec)
            saved=json.loads(status.read_text());return dict(run=spec.name,reused=True,status='complete',steps=saved['steps'],epochs=saved.get('epochs'),pid=os.getpid())
        started=time.time()
        atomic_json(status,dict(status='running',pid=os.getpid(),started=started,budget=spec.budget))
        start=time.perf_counter()
        try:
            with (run/'stdout.log').open('a',encoding='utf-8',buffering=1) as f,redirect_stdout(f),redirect_stderr(f):
                result=train(spec.config,run,spec.seed,spec.budget,data,stop_requested=_STOP.is_set if _STOP is not None else None)
            reached=result.get('epochs')==spec.epochs if spec.epochs is not None else result['steps']==spec.budget
            if result['status']!='complete' or not reached or not final.exists():raise ValueError('Job did not reach its exact stopping target')
            verify(run/'raw');seal_job(run);verify_job(run,spec)
            result.update(run=spec.name,seconds=time.perf_counter()-start,reused=False,
                          pid=os.getpid(),started=started,ended=time.time(),threads=torch.get_num_threads())
            atomic_json(status,result);return result
        except BaseException:
            atomic_json(status,dict(status='failed',error=traceback.format_exc(),seconds=time.perf_counter()-start,
                                    pid=os.getpid(),started=started,ended=time.time()))
            raise


def ledger(root,specs):
    root=Path(root);rows=[]
    for s in specs:
        p=root/'runs'/s.name/'budget.json';r=json.loads(p.read_text()) if p.exists() else {}
        status=root/'runs'/s.name/'status.json'
        rows.append(dict(run=s.name,budget=s.budget,target_epochs=s.epochs,completed_epochs=r.get('completed_epochs',0),charged=r.get('charged_upper_bound',0),
            committed=r.get('committed',0),status=json.loads(status.read_text())['status'] if status.exists() else 'not_started'))
    if any(r['budget'] is not None and r['charged']>r['budget'] for r in rows):raise ValueError('Job budget exceeded')
    atomic_json(root/'budget_ledger.json',dict(planned=None if any(s.epochs is not None for s in specs) else sum(s.budget for s in specs),planned_epochs=sum(s.epochs or 0 for s in specs),charged=sum(r['charged'] for r in rows),jobs=rows))


def execute(selected,root,data,jobs,all_specs):
    selected=list(selected);start=time.perf_counter();results=[];error=None
    try:
        # A sibling can finish and free a process slot while another worker is
        # still initializing. Reject an invalid recovery setting before dispatch.
        for spec in selected:
            keep=spec.config.get('recording',{}).get('keep_recovery_copies',1)
            if int(keep)<1:
                raise ValueError(f'{spec.name}: recording.keep_recovery_copies must be at least 1')
        if jobs==1:
            for s in selected:
                print(f'[TRAIN] {s.name} '+(f'epochs={s.epochs}' if s.epochs is not None else f'budget={s.budget}'),flush=True)
                try:results.append(worker(s,root,data))
                finally:ledger(root,all_specs)
        else:
            ctx=mp.get_context('spawn');stop=ctx.Event()
            pool=ProcessPoolExecutor(max_workers=jobs,mp_context=ctx,initializer=initialize_worker,initargs=(stop,))
            remaining=iter(selected);pending={}
            try:
                for s in list(selected)[:jobs]:pending[pool.submit(worker,s,root,data)]=s
                for _ in range(min(jobs,len(selected))):next(remaining)
                while pending:
                    done,_=wait(pending,return_when=FIRST_COMPLETED)
                    # Observe every completed failure before submitting any replacement job.
                    completed=[f.result() for f in done]
                    for f in done:pending.pop(f)
                    for result in completed:
                        results.append(result);print(f'[DONE] {result["run"]} {len(results)}/{len(selected)}',flush=True)
                    ledger(root,all_specs)
                    for _ in done:
                        s=next(remaining,None)
                        if s is not None:pending[pool.submit(worker,s,root,data)]=s
            except BaseException:
                stop.set()
                for future in pending:future.cancel()
                raise
            finally:
                pool.shutdown(wait=True,cancel_futures=True)
                ledger(root,all_specs)
    except BaseException:
        error=traceback.format_exc()
        raise
    finally:
        p=Path(root)/'execution';p.mkdir(parents=True,exist_ok=True)
        atomic_json(p/f'{time.time_ns()}.json',dict(jobs=jobs,wall_seconds=time.perf_counter()-start,results=results,error=error))
    return results


def storage_preflight(root,c,specs):
    # Scale event data with interactions, and checkpoint/buffer data with their actual units.
    from configs.experiment import uses_demo
    q=ROOT/'result/engineering/complete.json';estimate=0;components={}
    if q.exists() and c['purpose']!='engineering-smoke':
        proof=json.loads(q.read_text());micro_root=ROOT/proof['root'];small=config(True)
        # Epoch jobs have variable cost: project four decisions per order-stage (dispatch/wait/events),
        # plus scenario allowance, then apply the existing storage headroom. This is an estimate,
        # not a training cutoff; the recorder also checks free disk before writing each chunk.
        from data.benchmark import instance_by_id
        epoch_cost={}
        for spec in specs:
            if spec.epochs is not None and spec.instance not in epoch_cost:
                inst=instance_by_id(c,ROOT/c['experiment']['data'],spec.instance)
                epoch_cost[spec.instance]=4*inst.order_count*inst.stage_count
        planned=sum(s.budget if s.budget is not None else int((s.epochs*epoch_cost[s.instance]+s.config['demonstration']['steps'])/(1-c['scenario']['budget_fraction'])) for s in specs)
        components['checkpoints_and_buffers']=0
        measurements=json.loads((micro_root/'probes/resources.json').read_text())['methods']
        components['trajectory']=max([proof['raw_bytes_per_interaction'],
            *(r['raw_bytes_per_interaction'] for r in measurements.values())])*planned
        order_ratio=max(c['data']['orders'])/max(small['data']['orders']);cell_ratio=len(cells(design(c)))/len(cells(design(small)))
        for spec in specs:
            measured=measurements[spec.method]
            components['checkpoints_and_buffers']+=measured['recovery_bytes']*c['recording']['keep_recovery_copies']
            components['checkpoints_and_buffers']+=measured['inference_bytes']*(len(spec.config['training']['milestones'])+2)
            if uses_demo(spec.method):components['checkpoints_and_buffers']+=measured['demonstration_bytes']
        components['evaluation_and_reports']=sum(p.stat().st_size for p in (micro_root/'evaluations').rglob('*') if p.is_file())*len(specs)/len(matrix(small))*cell_ratio*order_ratio
        estimate=int(sum(components.values())*c['recording']['preflight_headroom'])
    import shutil
    free=shutil.disk_usage(root).free
    atomic_json(Path(root)/'storage_estimate.json',dict(free_bytes=free,estimated_bytes=estimate,components_before_headroom=components,
        explanation='Measured full-capacity formal buffer/checkpoint sizes plus projected trajectories/evaluation, with configured headroom; not a measured full-run size.'))
    disk_check(root,estimate,c['recording']['minimum_free_gb'])


def memory_preflight(root,jobs,specs):
    from result.resources import memory_info
    proof=json.loads((ROOT/'result/engineering/complete.json').read_text())
    measured=json.loads((ROOT/proof['root']/'probes/resources.json').read_text())
    available=memory_info()['available_bytes']
    # The per-worker requirement follows the heaviest method actually scheduled (the formal matrix includes them all).
    peak=max(measured['methods'][m]['peak_memory_bytes'] for m in {s.method for s in specs});worker_bytes=int(peak*1.25)
    required=worker_bytes*jobs+4*2**30
    atomic_json(Path(root)/'memory_preflight.json',dict(jobs=jobs,available_bytes=available,required_bytes=required,
        per_worker_bytes=worker_bytes,recommended_jobs=max(0,min(config()['runtime']['jobs'],(available-4*2**30)//worker_bytes))))
    if available<required:raise RuntimeError(f'Insufficient RAM for {jobs} jobs; see {root}/memory_preflight.json and use a lower concurrency')


def retire_stale_smoke_data(c,data):
    """Engineering-only: smoke data generated under an older configuration fingerprint is moved aside, never deleted."""
    from data.benchmark import dataset_identity
    data=Path(data);manifest=data/'manifest.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text(encoding='utf-8'))
        if saved['fingerprint']!=dataset_identity(c):
            stale=data.with_name(f"{data.name}_stale_{saved['fingerprint'][:12]}");data.rename(stale)
            print(f'[DATA] smoke data configuration changed; previous set kept at {stale}',flush=True)


def run(stage,jobs,micro=False,study='formal',instance_id=None):
    c=config(micro);root,data=paths(micro,jobs,study)
    if instance_id is not None:
        if study!='instance':raise ValueError('Instance selection is only supported by the instance study')
        # Validate against fixed IDs before using the selection as a directory name.
        from result.instance import study_instances
        c['instance_study']['selected_instance']=instance_id
        study_instances(c,data)
        root=root/instance_id
    if study!='formal' and not micro:c['purpose']=study
    if micro:retire_stale_smoke_data(c,data)
    with run_lock(root):
        # The teacher is selected on the fixed validation split before any job identity is frozen.
        c=resolve_teacher(c,data)
        if study=='instance':
            _run_instance_study(stage,jobs,micro,c,root,data);print(f'[OK] {stage}: {root}',flush=True);return
        specs=matrix(c,study)
        prepare_study(c,root,data,specs);ledger(root,specs)
        if stage in ('main','comparators','sensitivity','all'):
            storage_preflight(root,c,specs)
            if not micro:memory_preflight(root,jobs,specs)
            execute([s for s in specs if stage=='all' or s.group==stage],root,data,jobs,specs)
        if stage in ('evaluate','all'):
            from result.evaluation import evaluate_matrix,latency
            evaluate_matrix(root,data,c,specs);latency(root,c,specs)
        if stage in ('exact','all'):
            from result.offline import evaluate
            evaluate(root,data,c)
        if stage in ('statistics','all'):
            from result.statistics import aggregate
            aggregate(root,data,c,specs)
        if stage in ('export','all'):
            from result.export import export
            export(root,data,c,specs)
        if stage=='all':
            atomic_json(root/'complete.json',dict(purpose=c['purpose'],study=study,training=sum(s.budget for s in specs),
                source=source_hash(),assets=digest(root/'paper_assets/manifest.json')))
            if study=='pilot' and not micro:
                from result.pilot import verdict
                verdict(root,c,specs)
    print(f'[OK] {stage}: {root}',flush=True)


def _run_instance_study(stage,jobs,micro,c,root,data):
    """Single-instance convergence study: each job trains on one fixed instance of instance_study.split (result/instance.py)."""
    from result import instance
    ids=list(instance.study_instances(c,data));specs=matrix(c,'instance',ids)
    prepare_study(c,root,data,specs);ledger(root,specs)
    if stage in ('main','all'):
        storage_preflight(root,c,specs)
        if not micro:memory_preflight(root,jobs,specs)
        execute(specs,root,data,jobs,specs)
    if stage in ('evaluate','all'):instance.evaluate(root,data,c,specs)
    if stage in ('exact','all'):instance.exact(root,data,c)
    if stage in ('statistics','all'):instance.aggregate(root,data,c,specs)
    if stage in ('export','all'):instance.export(root,data,c,specs)
    if stage=='all':
        atomic_json(root/'complete.json',dict(purpose=c['purpose'],study='instance',training=json.loads((root/'budget_ledger.json').read_text())['charged'],epochs=sum(s.epochs or 0 for s in specs),
            source=source_hash(),assets=digest(root/'paper_assets/manifest.json')))


def smoke(jobs=1):
    with run_lock(ROOT/'result/engineering/smoke_owner'):
        return _smoke(jobs)


def _smoke(jobs):
    from result.engineering import counted,summarize
    from result.acceptance import verify_study,runtime_key,verify_files
    from scripts.acceptance_probes import run_probes
    torch.set_num_threads(config()['runtime']['threads'])
    signature=smoke_identity();proof=ROOT/'result/engineering/complete.json'
    runtime=runtime_info()
    if proof.exists() and json.loads(proof.read_text())['identity']==signature:
        saved=json.loads(proof.read_text());root=ROOT/saved['root']
        if runtime_key(saved['runtime'])==runtime_key(runtime) and jobs<=saved['validated_jobs']:
            verify_study(root,ROOT/'data/instances/smoke',config(True),matrix(config(True)))
            verify_files(root,saved['evidence'])
            print('[OK] Current engineering acceptance already complete');return saved
    start=time.perf_counter()
    before=summarize()['charged_upper_bound']
    root,_=paths(True,jobs);root.mkdir(parents=True,exist_ok=True)
    result=subprocess.run([sys.executable,'-B','-X','utf8','-m','pytest','tests','-q','--disable-warnings','--maxfail=1',
        f'--junitxml={root / "pytest.xml"}'],cwd=ROOT)
    if result.returncode:raise RuntimeError('Regression tests failed; formal training not started')
    with counted('smoke:parent'):
        run('all',jobs,True)
        run('all',jobs,True,study='instance')   # the single-instance study on one micro instance
        # Actual scenario labels must reach the preference optimizer; this is not a performance run. The probe starts from
        # an uninitialized policy (no_demo) so that the rule challenger wins reliably and the improved-action update fires.
        from agent.training import train
        c=config(True);c['method']='no_demo';probe_budget=c['smoke']['scenario_probe_budget']
        c['training']['milestones']=[probe_budget//2,probe_budget];c['training']['evaluate_every']=probe_budget
        for regime in c['data']['regimes']:regime['due']=list(c['smoke']['probe_due_factor'])  # Engineering-only tight deadlines exercise contested queries.
        root,data=paths(True,jobs);probe=root/'scenario_probe';probe_data=probe/'data'
        # Its tighter training distribution has a separate engineering data identity; the probe also exercises teacher selection.
        c['teacher']='auto'
        with run_lock(probe):
            c=resolve_teacher(c,probe_data);out=train(c,probe,29,c['smoke']['scenario_probe_budget'],probe_data)
        history=[json.loads(x) for x in (probe/'log.jsonl').read_text().splitlines()]
        if not any((r.get('preference_gradient') or 0)>0 and r.get('preference_steps',0)>0 for r in history):raise AssertionError('No nonzero accepted preference learning in smoke')
        raw_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
        charged=sum(s.budget for s in matrix(config(True)))+out['steps']
        raw_dirs=[* (root/'runs').glob('*/raw'),probe/'raw']
        trajectory_bytes=sum(p.stat().st_size for folder in raw_dirs for p in folder.rglob('*') if p.is_file())
        recorded_steps=sum(json.loads((folder/'manifest.json').read_text())['steps'] for folder in raw_dirs)
        probes=run_probes(root,data,config(True),matrix(config(True)),jobs)
        probes['pytest.xml']=digest(root/'pytest.xml')
        verify_study(root,data,config(True),matrix(config(True)))
    accounting=summarize()
    saved=dict(identity=signature,root=root.relative_to(ROOT).as_posix(),seconds=time.perf_counter()-start,
        raw_bytes_per_interaction=trajectory_bytes/max(recorded_steps,1),recorded_bytes=raw_bytes,training_smoke_interactions=charged,
        formal_training_started=False,runtime=runtime,validated_jobs=jobs,
        interactions=accounting['charged_upper_bound']-before,engineering_total=accounting['charged_upper_bound'],
        evidence=probes)
    atomic_json(proof,saved)
    print(f'[OK] Engineering acceptance: {proof}',flush=True)
    return saved


def entry(stage,study='formal'):
    runtime=config()['runtime']
    parser=argparse.ArgumentParser(description=f'Fixed-cell scheduling study ({study}): {stage}')
    parser.add_argument('jobs',type=int,nargs='?',default=runtime['jobs'],
                        help=f"concurrent CPU jobs; default and upper cap runtime.jobs={runtime['jobs']}")
    if study=='instance':
        parser.add_argument('--instance',dest='instance_id',help='Train only this fixed instance; outputs go to the configured instance_study root/<ID>/')
    args=parser.parse_args()
    if args.jobs<1:parser.error('concurrency must be a positive integer')
    jobs=min(args.jobs,runtime['jobs'],max(1,os.cpu_count() or 1))
    if jobs!=args.jobs:print(f"[RESOURCE] requested {args.jobs}; using {jobs} CPU jobs, {runtime['threads']} thread(s) each")
    if stage=='smoke':smoke(jobs);return
    if stage in ('main','comparators','sensitivity','all'):smoke(jobs)
    run(stage,jobs,study=study,instance_id=getattr(args,'instance_id',None))
