"""Completed scheduling episodes, not PPO update iterations, define the epoch axis."""
from collections import defaultdict
from pathlib import Path
import json
import bisect
import numpy as np
from result.recording import records
from result.instance_plotting import _summary


def reconstruct(raw):
    """Recover objective values from resolved order outcomes in actual completion order.

    Global real-step indices come from the decision stream. Truncations and budget-end
    snapshots never count; scenario, demonstration and evaluation episodes are excluded.
    """
    expected={r['episode_id']:len(r['initial']['status']) for r in records(raw,'episodes') if r['kind']=='real'}
    outcomes=defaultdict(dict)
    for r in records(raw,'orders'):
        if r['episode_id'].startswith('real_') and r['episode_reason']=='resolved':
            orders=outcomes[r['episode_id']]
            if r['order'] in orders or r['outcome'] not in (0,1):raise ValueError('Invalid resolved order outcomes')
            orders[r['order']]=r['outcome']
    result=[];real=0;seen=set()
    for r in records(raw,'decisions'):
        if not r['episode_id'].startswith('real_'):continue
        real+=1
        if not r['done'] or not r['info']['terminated'] or r['info']['truncated']:continue
        key=r['episode_id'];orders=outcomes.pop(key,None)
        if not orders or key in seen or sorted(orders)!=list(range(expected.get(key,0))):
            raise ValueError('Missing or duplicate completed episode')
        seen.add(key)
        result.append(dict(epoch=len(result)+1,episode_id=key,eta=sum(orders.values())/len(orders),real_steps=real))
    if outcomes:raise ValueError('Resolved outcomes lack terminal decisions')
    if not result:raise ValueError('No completed training epochs')
    return result


def episode_curves(root,specs):
    rows=[]
    for s in specs:
        run=Path(root)/'runs'/s.name
        raw=reconstruct(run/'raw')
        if s.epochs is not None:
            logged=json.loads((run/'epochs.json').read_text())
            if logged['target']!=s.epochs or len(raw)!=s.epochs:raise ValueError('Epoch target mismatch')
            fields=('epoch','episode_id','eta','real_steps')
            if [{k:r[k] for k in fields} for r in logged['rows']]!=raw:raise ValueError('Epoch log does not match raw outcomes')
        for r in raw:rows.append(dict(run=s.name,method=s.method,instance_id=s.instance,seed=s.seed,**r))
    return rows


def summarize_epochs(rows,specs):
    lookup=defaultdict(dict)
    for r in rows:
        epoch=int(r['epoch'])
        if epoch in lookup[r['run']]:raise ValueError('Duplicate epoch')
        lookup[r['run']][epoch]=r['eta']
    groups=defaultdict(list)
    for s in specs:
        points=lookup[s.name]
        if sorted(points)!=list(range(1,len(points)+1)) or not points:raise ValueError('Missing epoch or seed')
        groups[s.instance,s.method].append(s)
    result=[]
    for (instance,method),runs in groups.items():
        if len({s.seed for s in runs})!=len(runs):raise ValueError('Duplicate seed')
        for epoch in range(1,min(len(lookup[s.name]) for s in runs)+1):
            result.append(_summary(instance,method,'training_eta','epoch',epoch,[lookup[s.name][epoch] for s in runs]))
    return result


def diagnostic_rows(episodes,histories,specs):
    result=[]
    for s in specs:
        endings=[int(r['real_steps']) for r in episodes if r['run']==s.name];accepted=0
        for h in histories[s.name]:
            accepted+=h.get('preference_steps',0)
            epoch=bisect.bisect_right(endings,int(h['real_steps']))
            if s.epochs is not None and epoch!=h['epoch']:raise ValueError('Diagnostic epoch mismatch')
            for metric in ('value_loss','entropy','kl','accepted_preference_steps'):
                value=accepted if metric=='accepted_preference_steps' else h.get(metric)
                if value is not None:
                    if not np.isfinite(value):raise ValueError('Nonfinite diagnostic')
                    result.append(dict(run=s.name,method=s.method,instance_id=s.instance,seed=s.seed,
                        epoch=epoch,update=h.get('update',h['epoch']),metric=metric,value=value))
    return result


def rolling(values,window=50):
    values=np.asarray(values,float);sums=np.r_[0.,np.cumsum(values)]
    end=np.arange(1,len(values)+1);start=np.maximum(0,end-window)
    return (sums[end]-sums[start])/(end-start)


def draw(episodes,final,exact,specs,summaries,diagnostics,save):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter,MaxNLocator
    methods=list(dict.fromkeys(s.method for s in specs));ids=list(dict.fromkeys(s.instance for s in specs))
    colors={m:plt.get_cmap('tab10')(i) for i,m in enumerate(methods)}
    for instance in ids:
        suffix='' if len(ids)==1 else '_'+instance
        selected=[s for s in specs if s.instance==instance];names=list(dict.fromkeys(s.method for s in selected))
        legacy=any(s.epochs is None for s in selected)
        note='Historical interaction-budget runs; lengths differ. No new training.' if legacy else f"Stopped after {selected[0].epochs} completed episodes per run."
        fig,ax=plt.subplots(figsize=(11,6))
        for m in names:
            rs=[r for r in summaries if r['instance_id']==instance and r['method']==m]
            ax.plot([r['x'] for r in rs],rolling([r['mean'] for r in rs]),color=colors[m],lw=1.6,label=f"{m} (n={rs[0]['n_seeds']})")
        def reference(ax):
            e=exact.get(instance,{})
            if e.get('eta') not in ('',None):ax.axhline(float(e['eta']),ls=':',color='.2',lw=1,label='CP-SAT offline reference')
            rules=[float(r['final_greedy_eta']) for r in final if r['instance_id']==instance and int(r['seed'])==0]
            if rules:ax.axhline(max(rules),ls='--',color='.5',lw=1,label='Best rule')
        def axis(ax):
            ax.set(xlabel='Completed scheduling episodes (epoch)',ylabel='Training fulfillment',ylim=(0,1.02))
            ax.yaxis.set_major_formatter(PercentFormatter(1));ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(alpha=.15);ax.set_xlim(left=0)
        reference(ax);axis(ax);ax.legend(ncol=4,loc='lower right',fontsize=8)
        ax.set_title(instance+' — training convergence (50-episode trailing mean)')
        fig.text(.5,.025,note+' Equal epochs do not equalize interactions.',ha='center',fontsize=8)
        save(fig,'instance_convergence_epoch'+suffix,rect=(0,.06,1,1))

        cols=min(3,len(names));nrows=int(np.ceil(len(names)/cols))
        fig,axes=plt.subplots(nrows,cols,figsize=(5*cols,3.7*nrows),squeeze=False,sharey=True)
        xmax=max(r['epoch'] for r in episodes if r['instance_id']==instance)
        for ax,m in zip(axes.flat,names):
            for j,s in enumerate(s for s in selected if s.method==m):
                rs=[r for r in episodes if r['run']==s.name];x=[r['epoch'] for r in rs];y=[r['eta'] for r in rs];color=plt.get_cmap('tab10')(j)
                ax.scatter(x,y,s=2,color=color,alpha=.17,rasterized=True)
                ax.plot(x,rolling(y),color=color,lw=1.2,label=f'Seed {s.seed}')
            axis(ax);ax.set_xlim(0,xmax*1.02);ax.set_title(m);ax.legend(fontsize=8,loc='lower right')
        for ax in list(axes.flat)[len(names):]:ax.axis('off')
        fig.suptitle(instance+' — one dot per completed episode; lines: trailing mean (50)',fontsize=12)
        fig.text(.5,.012,note,ha='center',fontsize=9)
        save(fig,'instance_epoch_seeds'+suffix,rect=(0,.035,1,.95))

        fig,axes=plt.subplots(2,2,figsize=(12,8))
        seeds=sorted({s.seed for s in selected});styles=['-','--',':','-.']
        for ax,metric,label in zip(axes.flat,('value_loss','entropy','kl','accepted_preference_steps'),
                                  ('Value loss (symlog)','Policy entropy','Accepted PPO KL','Cumulative accepted preference updates')):
            for s in selected:
                rs=[r for r in diagnostics if r['run']==s.name and r['metric']==metric]
                if rs:ax.plot([r['epoch'] for r in rs],[r['value'] for r in rs],color=colors[s.method],alpha=.7,lw=.8,ls=styles[seeds.index(s.seed)%4],
                    label=s.method if s.seed==next(t.seed for t in selected if t.method==s.method) else None)
            ax.set(title=label,xlabel='Completed scheduling episodes (epoch)');ax.grid(alpha=.15);ax.set_xlim(left=0)
            if metric=='value_loss':ax.set_yscale('symlog',linthresh=.001)
        handles,labels=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,ncol=6,loc='lower center',bbox_to_anchor=(.5,.025),frameon=False)
        fig.suptitle(instance+' — optimizer diagnostics by completed epoch')
        fig.text(.5,.012,'Each path is one seed (solid / dashed / dotted in seed order). Real optimizer updates only; no seed averaging.',ha='center',fontsize=8)
        save(fig,'instance_epoch_diagnostics'+suffix,rect=(0,.09,1,.95))
