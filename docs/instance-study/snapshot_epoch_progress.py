"""Read-only training audit; write an immutable progress snapshot, never official assets."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from datetime import datetime,timezone
from collections import Counter
import io,json,hashlib,math,time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from configs.experiment import RunSpec,identity
from result.acceptance import verify_job,verify_files
from result.provenance import source_hash
from result.storage import atomic_json,write_csv,digest,object_hash
from result.epoch_plotting import rolling,diagnostic_rows


def main():
    torch.set_num_threads(1)
    began=datetime.now(timezone.utc)
    root=ROOT/'result/instance_epochs/CS24-R1.3-K1.5-r1'
    target=root/'progress'/began.strftime('%Y%m%dT%H%M%SZ');target.mkdir(parents=True)
    specs=[RunSpec(**s) for s in json.loads((root/'matrix.json').read_text())['jobs']]
    assert len(specs)==18 and {s.epochs for s in specs}=={1500}
    frozen=json.loads((root/'freeze.json').read_text())
    code=source_hash();assert frozen['training_source']==code
    rows=[];episodes=[];histories={};inputs={};issues=[]
    for s in specs:
        run=root/'runs'/s.name;p=run/'status.json'
        status=json.loads(p.read_text()) if p.exists() else {'status':'not_started'}
        row=dict(run=s.name,method=s.method,seed=s.seed,status=status['status'],epochs=0,target=1500,
                 steps=0,real=0,scenario=0,demonstration=0,lost=0,pid=status.get('pid'),
                 last50_eta=None,best_eta=None,usable_labels=0,accepted_preference_updates=0,rollbacks=0)
        if status['status']=='failed':issues.append(f'{s.name}: failed: {status.get("error")}')
        cp=run/'checkpoint_last.pt'
        if cp.exists():
            # Open once: atomic replacement by the worker cannot mix two checkpoints.
            payload=cp.read_bytes();state=torch.load(io.BytesIO(payload),weights_only=False,map_location='cpu')
            inputs[f'runs/{s.name}/checkpoint_last.pt']=hashlib.sha256(payload).hexdigest()
            del payload
            assert (state['source_hash'],state['identity'],state['seed'])==(code,identity(s.config),s.seed)
            h=state['episode_history'];history=state['history'];histories[s.name]=history
            assert [r['epoch'] for r in h]==list(range(1,len(h)+1)) and len(h)<=1500
            assert len(h)==state['episodes']==state['epoch']
            assert all(math.isfinite(r['eta']) and 0<=r['eta']<=1 for r in h)
            assert len({r['episode_id'] for r in h})==len(h)
            assert all(b['real_steps']>a['real_steps'] for a,b in zip(h,h[1:]))
            assert all(torch.isfinite(t).all() for t in state['model'].values() if torch.is_floating_point(t))
            for entry in history:
                assert all(not isinstance(v,float) or math.isfinite(v) for v in entry.values())
            assert state['steps']==sum((state['real_steps'],state['scenario_steps'],state['demonstrations'].steps,state['lost_upper_bound']))
            assert state['evaluation_steps']==0
            if status['status']=='complete':
                verify_job(run,s)
            else:
                raw=state['recorder']
                inventory={r['file']:r['sha256'] for r in [*raw['chunks'],*raw['instances'].values(),*raw.get('artifacts',{}).values()]}
                verify_files(run/'raw',inventory)
                assert sum(r['rows'] for r in raw['chunks'] if r['stream']=='decisions')==raw['steps']
            row.update(epochs=len(h),steps=state['steps'],real=state['real_steps'],scenario=state['scenario_steps'],
                demonstration=state['demonstrations'].steps,lost=state['lost_upper_bound'],
                last50_eta=float(np.mean([r['eta'] for r in h[-50:]])) if h else None,
                best_eta=max((r['eta'] for r in h),default=None),usable_labels=state['usable_labels'],
                accepted_preference_updates=sum(r.get('preference_steps',0) for r in history),
                rollbacks=sum(r.get('rollout_rollback',0) for r in history),updates=state['update'],
                log_age_seconds=max(0,time.time()-(run/'log.jsonl').stat().st_mtime) if (run/'log.jsonl').exists() else None,
                failed_raw_files=len(list(run.glob('failed_raw_*.json'))))
            episodes.extend(dict(run=s.name,method=s.method,seed=s.seed,instance_id=s.instance,**r) for r in h)
            if row['failed_raw_files']:issues.append(f'{s.name}: failed raw snapshots exist')
            if row['lost']:issues.append(f'{s.name}: lost interaction reservations exist')
            if status['status']=='running' and row['log_age_seconds'] is not None and row['log_age_seconds']>180:
                issues.append(f'{s.name}: log older than 180 seconds; investigate before inferring a hang')
            del state
        rows.append(row)
        print(f"{s.method} s{s.seed}: {row['status']} {row['epochs']}/1500",flush=True)
    ended=datetime.now(timezone.utc);counts=dict(Counter(r['status'] for r in rows))
    local=ended.astimezone().strftime('%Y-%m-%d %H:%M:%S UTC%z')
    methods=list(dict.fromkeys(s.method for s in specs));colors={m:plt.get_cmap('tab10')(i) for i,m in enumerate(methods)}
    by_run={s.name:[r for r in episodes if r['run']==s.name] for s in specs}
    summaries=[]
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    def save(fig,name,rect):
        fig.tight_layout(rect=rect)
        for ext in ('png','pdf','svg'):fig.savefig(target/f'{name}.{ext}',dpi=220)
        plt.close(fig)
    def axis(ax):
        ax.set(xlim=(0,1500),ylim=(0,1.02),xlabel='Completed scheduling episodes (epoch)',ylabel='Training fulfillment')
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.15)
    fig,ax=plt.subplots(figsize=(11,5.8));omitted=[]
    for m in methods:
        selected=[s for s in specs if s.method==m];end=min(len(by_run[s.name]) for s in selected)
        if not end:omitted.append(m);continue
        ys=np.asarray([[r['eta'] for r in by_run[s.name][:end]] for s in selected]);smoothed=np.asarray([rolling(y) for y in ys])
        mean=smoothed.mean(0);sd=smoothed.std(0,ddof=1);x=np.arange(1,end+1)
        ax.plot(x,mean,label=f'{m} (3 seeds; through epoch {end})',color=colors[m],lw=1.6)
        ax.fill_between(x,np.maximum(0,mean-sd),np.minimum(1,mean+sd),color=colors[m],alpha=.08)
        summaries.append(dict(method=m,seeds=3,common_epoch=end,last50_common_mean=float(mean[-1]),seed_sd=float(sd[-1])))
    axis(ax);ax.legend(ncol=2,loc='lower right',fontsize=8)
    ax.set_title('CS24-R1.3-K1.5-r1 — in-progress convergence (50-episode trailing mean)')
    fig.text(.5,.052,f'Snapshot: {local}. All curves use all 3 seeds at the same epoch. Shading: sample SD of smoothed seed curves.',ha='center',fontsize=8)
    fig.text(.5,.018,'Excluded from mean until every seed starts: '+(', '.join(omitted) or 'none')+'. No interpolation; not final greedy evaluation.',ha='center',fontsize=8)
    save(fig,'epoch_convergence_progress',(0,.10,1,1))

    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
    for ax,m in zip(axes.flat,methods):
        started=False
        for s in (s for s in specs if s.method==m):
            r=next(r for r in rows if r['run']==s.name);vals=by_run[s.name]
            if not vals:continue
            started=True;x=[v['epoch'] for v in vals];y=[v['eta'] for v in vals];color=plt.get_cmap('tab10')(s.seed-1)
            ax.scatter(x,y,s=2,alpha=.15,color=color,rasterized=True)
            ax.plot(x,rolling(y),lw=1.3,color=color,label=f"Seed {s.seed}: {len(vals)}/1500 ({r['status']})")
        axis(ax);ax.set_title(m)
        pending=[s.seed for s in specs if s.method==m and not by_run[s.name]]
        if not started:ax.text(.5,.5,'Queued — no training data yet',transform=ax.transAxes,ha='center',color='.4')
        else:
            ax.legend(loc='lower right',fontsize=8)
            if pending:ax.text(.02,.96,'Queued seeds: '+', '.join(map(str,pending)),transform=ax.transAxes,va='top',fontsize=8)
    fig.suptitle('CS24-R1.3-K1.5-r1 — individual seeds; every completed episode is a dot',fontsize=12)
    fig.text(.5,.015,f'{local} | Lines: 50-episode trailing mean. In-progress snapshot, not final results.',ha='center',fontsize=9)
    save(fig,'epoch_seed_progress',(0,.045,1,.95))

    active=[s for s in specs if by_run[s.name]]
    diag=diagnostic_rows(episodes,histories,active)
    fig,axes=plt.subplots(2,2,figsize=(12,8));styles=['-','--',':']
    for ax,metric,label in zip(axes.flat,('value_loss','entropy','kl','accepted_preference_steps'),('Value loss','Policy entropy','Accepted PPO KL','Cumulative accepted preference updates')):
        for s in active:
            rs=[r for r in diag if r['run']==s.name and r['metric']==metric]
            ax.plot([r['epoch'] for r in rs],[r['value'] for r in rs],color=colors[s.method],ls=styles[s.seed-1],alpha=.75,lw=.9,label=s.method if s.seed==1 else None)
        ax.set(xlim=(0,1500),title=label,xlabel='Completed scheduling episodes (epoch)');ax.grid(alpha=.15)
        if metric=='value_loss':ax.set_yscale('symlog',linthresh=.001)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.035),ncol=6,frameon=False)
    fig.suptitle('CS24-R1.3-K1.5-r1 — optimizer diagnostics (in progress)')
    fig.text(.5,.013,'Seed 1/2/3: solid/dashed/dotted. Real update locations; no seed averaging. '+local,ha='center',fontsize=8)
    save(fig,'epoch_diagnostics_progress',(0,.09,1,.95))
    write_csv(target/'jobs.csv',rows);write_csv(target/'epochs.csv',episodes);write_csv(target/'method_summary.csv',summaries);write_csv(target/'diagnostics.csv',diag)
    for p in root.glob('launches/*/stderr.log'):
        if p.stat().st_size:issues.append(f'Nonempty launcher stderr: {p.relative_to(root)}')
    report=dict(snapshot_started_at=began.isoformat(),snapshot_finished_at=ended.isoformat(),local_time=local,source=code,
        status_counts=counts,completed_epochs=sum(r['epochs'] for r in rows),target_epochs=27000,
        committed_interactions=sum(r['steps'] for r in rows),lost=sum(r['lost'] for r in rows),
        jobs=rows,common_epoch_summaries=summaries,issues=issues,inputs=inputs,
        audit='Completed jobs: full completion/checkpoint/raw hash verification. Running jobs: one durable checkpoint, finite weights/metrics, sequential epochs and its immutable raw files. No training/evaluation calls.',
        figures='Mean curves require all three seeds; smoothed over trailing 50 completed episodes; individual plots retain every episode.',
        output=str(target))
    atomic_json(target/'snapshot.json',report)
    atomic_json(target/'manifest.json',dict(assets={p.name:digest(p) for p in target.iterdir() if p.is_file()},source_script=digest(Path(__file__))))
    print(json.dumps({k:report[k] for k in ('local_time','status_counts','completed_epochs','committed_interactions','common_epoch_summaries','issues','output')},indent=2))


if __name__=='__main__':main()
