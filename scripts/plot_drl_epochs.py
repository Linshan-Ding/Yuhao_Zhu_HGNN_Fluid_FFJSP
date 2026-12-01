"""Plot sampled training returns against completed shop episodes and actual optimizer diagnostics."""
import argparse
import json
from pathlib import Path

from _bootstrap import ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from evaluate_drl_epochs import deep_entries, roster
from result.storage import atomic_json, digest, read_csv, write_csv
from train_drl_epochs import STUDY


ABLATION_LABELS={
    'initial':'Initial neural policy','prior_only':'Matched search only','neural_only':'Without direct search score',
    'reset_continuation':'Reset continuation network','shallow_prior':'Beam and demand search',
    'paired_search':'Round 8 fixed search','option_prior':'Round 7 fixed search','closed_search':'Round 9 fixed search',
    'attainable_only':'Attainable return only','cheap_only':'Short-horizon adviser','transfer_only':'Learned adviser only',
    'six_only':'Six-arrival planner','cohort_only':'Order-return heads only','actor_only':'Actor and projection only',
    'no_atoms':'Without return distribution','reference16':'16-scenario planner','prices_only':'Learned prices only',
    'uniform_prices':'Frozen price mixture','single_continuation':'One continuation value',
    'average_continuation':'Mean continuation value',
    **{k:f'Fixed price ({k})' for k in ('catalog','low','high','smooth','uniform','queue','deadline','queue_high')}
}


def smoothed(rows,w=50):
    return np.convolve(rows,np.ones(w)/w,mode='valid')


def curve(panel,values,label,color,show_raw=False):
    mat=np.asarray(values,dtype=float)*100
    if mat.shape!=(3,1500):
        raise ValueError(f'Incorrect seed/epoch counts for {label}: {mat.shape}')
    if show_raw:
        panel.scatter(np.arange(1,1501),mat.mean(0),s=3,color=color,alpha=.15,linewidths=0)
    y=np.array([smoothed(s) for s in mat])
    x=np.arange(50,1501)
    panel.fill_between(x,y.min(0),y.max(0),color=color,alpha=.10,linewidth=0)
    panel.plot(x,y.mean(0),label=label,color=color,linewidth=1.9)


def individual_epochs(values, number, dest, colors, complete=True):
    fig, panels = plt.subplots(3, 1, figsize=(9.4, 6.4), sharex=True, sharey=True)
    low = 2*int(np.floor(min(np.min(v) for v in values if len(v))*24/2))
    for seed, (raw, panel) in enumerate(zip(values, panels), 1):
        epochs = np.arange(1, len(raw)+1)
        completed = np.rint(np.asarray(raw) * 24).astype(int)
        color = colors[seed-1]
        panel.scatter(epochs, completed, color=color, s=5, alpha=.25, linewidths=0,
                      label='One observed training episode')
        if len(raw)>=50:
            panel.plot(epochs[49:], smoothed(completed), color=color, lw=1.8, label='Trailing 50 episodes')
        panel.axhline(19, ls=':', lw=1, color='#60656c')
        panel.set_ylabel(f'Seed {seed}\norders on time')
        if not complete:
            panel.text(.99,.10,f'{len(raw):,} / 1,500 episodes',ha='right',transform=panel.transAxes,fontsize=8)
        panel.spines[['top','right']].set_visible(False)
        panel.grid(axis='y', alpha=.16)
        panel.set_yticks([*range(low,19,2),19]);panel.set_ylim(low-.5,19.8)
    panels[0].legend(ncol=2, fontsize=8, frameon=False, loc='lower left')
    heading='1,500 observed training outcomes per seed' if complete else 'observed training outcomes so far'
    panels[0].set_title(f'Round {number} · {heading}',loc='left')
    panels[-1].set_xlabel('Completed training episodes (epoch)')
    last=max(map(len,values));panels[-1].set_xlim(0,max(last*1.012,12))
    if complete:
        panels[-1].set_xticks((0,250,500,750,1000,1250,1500))
    fig.tight_layout(); fig.savefig(dest/'training_by_seed.png', dpi=155, bbox_inches='tight'); plt.close(fig)


def recourse_diagnostics(seeds,number,dest,colors):
    if 'quantile_loss' not in seeds[0][0] or 'fixed_td' in seeds[0][0]:
        return
    fig,axes=plt.subplots(2,2,figsize=(9.4,6.2),sharex=True)
    for i,rows in enumerate(seeds):
        x=[int(r['epoch']) for r in rows];c=colors[i]
        axes[0,0].plot(x,[float(r['quantile_loss']) for r in rows],color=c,lw=1.1,label=f'Seed {i+1}')
        axes[0,1].plot(x,[float(r['nonzero_pairs'])/max(1,int(r['queries'])) for r in rows],color=c,lw=.8,alpha=.75)
        axes[1,0].plot(x,[float(r['elite_loss']) for r in rows],color=c,lw=1.1)
        axes[1,1].plot(x,[float(r['steps'])/1000 for r in rows],color=c,lw=1.1)
        axes[1,1].plot(x,[float(r['imagined_steps'])/1000 for r in rows],color=c,lw=1.1,ls='--')
    for a,title in zip(axes.flat,('Quantile value loss','Fraction of queries with different returns',
                                  'Self-imitation loss','Real (solid) and model (dashed) steps, thousands')):
        a.set_title(title,fontsize=10,loc='left');a.grid(axis='y',alpha=.18)
        a.spines[['top','right']].set_visible(False)
    axes[0,1].set_ylim(-.03,1.03);axes[0,0].legend(frameon=False,fontsize=8)
    for a in axes[1]:a.set_xlabel('Completed training episodes (epoch)')
    fig.suptitle(f'Round {number} · counterfactual learning during training',fontsize=12)
    fig.tight_layout();fig.savefig(dest/'recourse_diagnostics.png',dpi=155,bbox_inches='tight');plt.close(fig)


def incumbent_curve(seeds,dest,colors):
    if not any(rows and 'incumbent_orders' in rows[0] for rows in seeds):
        return
    fig,(ax,bx)=plt.subplots(2,1,figsize=(9.4,5.6),sharex=True)
    styles=['-','--',':']
    for i,rows in enumerate(seeds):
        x=[int(r['epoch']) for r in rows]
        ax.step(x,[int(r['incumbent_orders']) for r in rows],where='post',label=f'Seed {i+1}',
                lw=2.4-.35*i,ls=styles[i],color=colors[i])
        bx.step(x,[int(r['accepted_policies']) for r in rows],where='post',lw=1.5,color=colors[i],ls=styles[i])
    ax.set_ylabel('Orders on time (of 24)');bx.set_ylabel('Accepted policy versions')
    bx.set_xlabel('Completed real training episodes (epoch)')
    fitting=any(rows and 'posterior_updates' in rows[0] for rows in seeds)
    if fitting:
        end=max(int(r['epoch']) for rows in seeds for r in rows)
        if end>=720:
            for panel in (ax,bx):panel.axvline(720,color='#53555a',lw=1,ls=':')
        ax.set_title('Greedy policy by batch · provisional through epoch 720',loc='left')
    else:
        ax.set_title('Greedy policy retained after each batch of 12 real episodes',loc='left')
    ax.legend(frameon=False,ncol=3,fontsize=8)
    for p in (ax,bx):p.spines[['top','right']].set_visible(False);p.grid(axis='y',alpha=.18)
    fig.tight_layout();fig.savefig(dest/'greedy_policy.png',dpi=155,bbox_inches='tight');plt.close(fig)


def optimization_fields(seeds):
    if any(rows and 'fixed_td' in rows[0] for rows in seeds):
        return (('fixed_td','Fixed-shop five-step TD loss'),('generated_td','Generated-shop five-step TD loss'),
                ('gradient_norm','Gradient norm before clipping'),('quantile_loss','Policy-conditioned quantile loss'))
    return (('entropy','Policy entropy'),('critic_loss','Value loss'),('gradient_norm','Gradient norm before clipping'),
            ('approx_kl','PPO approximate KL'))


def final_optimization(seeds,number,dest,colors):
    fig,axes=plt.subplots(2,2,figsize=(9.4,6.0),sharex=True)
    for panel,(key,title) in zip(axes.flat,optimization_fields(seeds),strict=True):
        for i,rows in enumerate(seeds):
            panel.plot([int(r['epoch']) for r in rows],[float(r[key]) for r in rows],lw=1.1,
                       color=colors[i],alpha=.85,label=f'Seed {i+1}')
        panel.set_title(title,fontsize=10,loc='left');panel.grid(axis='y',alpha=.18)
        panel.spines[['top','right']].set_visible(False)
    axes[0,0].legend(ncol=3,frameon=False,fontsize=7)
    for a in axes[1]:a.set_xlabel('Completed real training episodes (epoch)')
    fig.suptitle(f'Round {number} · optimizer diagnostics',fontsize=12)
    fig.tight_layout();fig.savefig(dest/'optimization_final.png',dpi=155,bbox_inches='tight');plt.close(fig)


def intervention_training(seeds,number,dest,colors):
    if not any(rows and 'learner_intervention_rate' in rows[0] for rows in seeds):
        return
    fig,axes=plt.subplots(2,2,figsize=(9.4,5.9),sharex=True)
    quantities=(('learner_intervention_rate','Changed moves on sampled training states',100),
                ('incumbent_intervention_rate','Changed moves on the fixed training portfolio',100),
                ('learner_price','Learned cost for changing a dispatch',1),
                ('matched_value_loss','Training loss on paired terminal returns',1))
    for panel,(key,title,factor) in zip(axes.flat,quantities,strict=True):
        for seed,rows in enumerate(seeds):
            panel.plot([int(r['epoch']) for r in rows],[factor*float(r[key]) for r in rows],
                       lw=1.2,color=colors[seed],label=f'Seed {seed+1}')
        if factor==100:panel.set_ylabel('Decisions (%)')
        panel.set_title(title,loc='left',fontsize=9);panel.grid(axis='y',alpha=.2)
        panel.spines[['top','right']].set_visible(False)
    axes[0,0].legend(frameon=False,ncol=3,fontsize=7)
    for panel in axes[1]:panel.set_xlabel('Completed training episodes (epoch)')
    fig.suptitle(f'Round {number} · learning when to intervene',fontsize=12)
    fig.tight_layout();fig.savefig(dest/'interventions.png',dpi=155,bbox_inches='tight');plt.close(fig)


def forecast_training(seeds,number,dest,colors):
    if not any(rows and 'posterior_updates' in rows[0] for rows in seeds):
        return
    fig,axes=plt.subplots(2,2,figsize=(9.4,6.1),sharex=True)
    for index,rows in enumerate(seeds):
        if not rows:continue
        color=colors[index]
        x=np.array([int(r['epoch']) for r in rows])
        active=np.array([int(r['posterior_updates'])>0 for r in rows])
        if active.any():
            axes[0,0].plot(x[active],[float(r['posterior_loss']) for r,flag in zip(rows,active) if flag],
                           label=f'Seed {index+1}',color=color,lw=1.05)
        cumulative_gain=np.cumsum([float(r['real_paired_gain'] or 0) for r in rows])
        axes[0,1].plot(x,cumulative_gain,color=color,lw=1.05)
        nonzero=np.cumsum([int(r['nonzero_model_probes']) for r in rows])
        pairs=np.cumsum([int(r['model_paired_probes']) for r in rows])
        axes[1,0].plot(x,100*nonzero/np.maximum(pairs,1),color=color,lw=1.05)
        valid=[r for r in rows if r['incumbent_model_eta'] not in ('',None)]
        if valid:
            axes[1,1].plot([int(r['epoch']) for r in valid],[100*float(r['incumbent_model_eta']) for r in valid],
                           color=color,lw=1.2)
    labels=('Training loss on simulated terminal returns','Cumulative effect of fixed-shop probes (orders)',
            'Model interventions changing the terminal return (%)','Retained policy on the training portfolio (%)')
    last=max(int(r['epoch']) for rows in seeds for r in rows)
    for panel,title in zip(axes.flat,labels,strict=True):
        if last>=720:panel.axvline(720,color='#53555a',lw=.8,ls=':')
        panel.set_title(title,fontsize=9,loc='left')
        panel.grid(axis='y',alpha=.18);panel.spines[['top','right']].set_visible(False)
    if last<720:
        axes[1,1].text(.5,.5,'First portfolio evaluation at epoch 720',transform=axes[1,1].transAxes,
                       ha='center',va='center',fontsize=8)
    axes[0,0].legend(frameon=False,ncol=3,fontsize=7)
    for panel in axes[1]:panel.set_xlabel('Completed real training episodes (epoch)')
    fig.suptitle(f'Round {number} · learning from attainable dispatch returns',fontsize=12)
    fig.tight_layout();fig.savefig(dest/'attainable_returns.png',dpi=155,bbox_inches='tight');plt.close(fig)


def training_roles(seeds,number,dest,colors):
    if any(rows and rows[0].get('role')=='epsilon_greedy' for rows in seeds):
        groups=(('Epsilon-greedy Q policy',{'epsilon_greedy'}),('Branch exploration',{'branch_explore'}),
                ('Replayed feasible path',{'witness_replay'}),('Updated greedy Q policy',{'greedy_after'}))
        query_training_roles(seeds,number,dest,colors,groups)
        return
    if any(rows and rows[0].get('role')=='on_policy_ppo' for rows in seeds):
        sampled_policy_curves(seeds,number,dest,colors)
        if any(any(r.get('role')=='witness_replay' for r in rows[:12]) for rows in seeds):
            groups=(('On-policy PPO',{'on_policy_ppo'}),('Branch exploration',{'branch_explore'}),
                    ('Feasible graph witness',{'witness_replay'}),('Updated greedy actor',{'greedy_after'}))
        else:
            groups=(('On-policy exploration',{'on_policy_ppo'}),('Greedy reference',{'greedy_reference'}),
                    ('Multi-step tree exploration',{'tree_explore','tree_prefix','tree_best'}),
                    ('Deployment proposals',{'persistent_ppo','tree_projection','ppo_tree_projection'}))
        query_training_roles(seeds,number,dest,colors,groups)
        return
    if any(rows and rows[0].get('role')=='exploration' for rows in seeds):
        query_training_roles(seeds,number,dest,colors)
        return
    if not any(rows and rows[0].get('role')=='exploratory_ppo' for rows in seeds):
        return
    paired=any(any(r['role']=='paired_reference' for r in rows) for rows in seeds)
    names=['Exploration from episode start','Exploration after a replayed prefix','Greedy policy proposals']
    if paired:names.append('Reference and alternative on the same order stream')
    fig,axes=plt.subplots(2,2,figsize=(9.4,6.1),sharex=True,sharey=True)
    for seed,rows in enumerate(seeds):
        series=[[] for _ in range(5)]
        for begin in range(0,len(rows),12):
            block=rows[begin:begin+12]
            if len(block)!=12:raise ValueError('Uncommitted proposal batch in role-specific curves')
            groups=([],[],[],[],[])
            for r in block:
                role=r['role']
                which=(int(bool(int(r.get('replayed_steps',0) or 0))) if role=='exploratory_ppo' else
                       3 if role=='paired_reference' else 4 if role=='paired_alternative' else 2)
                groups[which].append(int(r['completed']))
            for line,g in zip(series,groups,strict=True):
                line.append(float(np.mean(g)) if g else np.nan)
        for part,values in enumerate(series):
            if not values or not np.any(np.isfinite(values)) or (part>2 and not paired):continue
            # Smooth within each seed and role. Every contributing episode keeps its observed return.
            y=np.array([np.mean([v for v in values[max(0,i-9):i+1] if np.isfinite(v)])
                        if np.any(np.isfinite(values[max(0,i-9):i+1])) else np.nan for i in range(len(values))])
            axes.flat[min(part,3)].plot(12*np.arange(1,len(values)+1),y,color=colors[seed],lw=1.25,
                ls='--' if part==4 else '-',label=f'Seed {seed+1}' if part==0 else None)
    for index,panel in enumerate(axes.flat):
        if index>=len(names):panel.set_visible(False);continue
        panel.set_title(names[index],loc='left',fontsize=9)
        panel.grid(axis='y',alpha=.18);panel.spines[['top','right']].set_visible(False)
        if index%2==0:panel.set_ylabel('On-time orders (of 24)')
        if index>=2:panel.set_xlabel('Completed real training episodes (epoch)')
    if paired:
        axes[1,1].text(.02,.03,'Solid: reference    Dashed: alternative',fontsize=7,transform=axes[1,1].transAxes)
    axes[0,0].legend(frameon=False,ncol=3,fontsize=7)
    fig.suptitle(f'Round {number} · training outcomes by role, trailing 10 batch means',fontsize=12)
    fig.tight_layout();fig.savefig(dest/'training_roles.png',dpi=155,bbox_inches='tight');plt.close(fig)


def sampled_policy_curves(seeds,number,dest,colors):
    """Plot sampled PPO and directly executed greedy returns at their own actual epoch indices."""
    active=[(s,rows) for s,rows in enumerate(seeds,1) if rows]
    fig,axs=plt.subplots(len(active),1,figsize=(9,1.95*len(active)+1.6),sharex=True,sharey=True,
                         squeeze=False,layout='constrained')
    exported=[];end=max(len(rows) for _,rows in active)
    for ax,(seed,rows) in zip(axs[:,0],active,strict=True):
        stochastic=[];greedy=[]
        for i in range(0,len(rows),12):
            block=rows[i:i+12]
            if [int(r['epoch']) for r in block]!=list(range(i+1,i+13)):
                raise ValueError('A sampled-policy curve needs complete ordered training batches')
            roles=[r['role'] for r in block]
            if 'witness_replay' in roles:
                if roles!=['on_policy_ppo']*8+['branch_explore','witness_replay','greedy_before','greedy_after']:
                    raise ValueError('Incomplete population-graph batch')
                observed=(*block[:8],block[-1])
            else:
                if (roles[:3]!=['on_policy_ppo']*3 or roles[8]!='greedy_reference'
                        or sum(role in ('on_policy_ppo','greedy_reference') for role in roles)!=4):
                    raise ValueError('An exploratory or greedy epoch has been misidentified')
                observed=(*block[:3],block[8])
            for row in observed:
                epoch,count,orders=(int(row[k]) for k in ('epoch','completed','orders'))
                percent=100*count/orders
                field=dict(seed=seed,epoch=epoch,role=row['role'],on_time=count,orders=orders,observed_pct=percent,
                           ppo_sample='',trailing_30_ppo_pct='')
                if row['role']=='on_policy_ppo':
                    stochastic.append((epoch,percent))
                    field['ppo_sample']=len(stochastic)
                    if len(stochastic)>=30:
                        field['trailing_30_ppo_pct']=float(np.mean([r[1] for r in stochastic[-30:]]))
                else:
                    greedy.append((epoch,percent))
                exported.append(field)
        x,y=np.array(stochastic).T
        gx,gy=np.array(greedy).T
        ax.scatter(x,y,s=8,color='#777d83',alpha=.35,linewidths=0,label='Observed stochastic PPO return')
        if len(y)>=30:
            ax.plot(x[29:],smoothed(y,30),color=colors[seed-1],lw=2,label='Trailing 30 PPO samples')
        ax.plot(gx,gy,color='#383b43',ls='none',marker='|',ms=7,markeredgewidth=1.4,
                label='Observed greedy rollout')
        ax.set_title(f'Seed {seed}',loc='left',fontsize=10)
        ax.set_ylabel('On time (%)');ax.set_xlim(0,max(24,end)*1.01)
        ax.grid(axis='y',alpha=.18);ax.spines[['top','right']].set_visible(False)
    handles,labels={},[]
    for ax in axs[:,0]:
        for handle,label in zip(*ax.get_legend_handles_labels(),strict=True):
            if label not in handles:handles[label]=handle;labels.append(label)
    axs[0,0].legend([handles[label] for label in labels],labels,ncol=3,frameon=False,fontsize=8,loc='lower right')
    axs[-1,0].set_xlabel('Completed fixed-shop training epochs')
    if end==1500:axs[-1,0].set_xticks((0,250,500,750,1000,1250,1500))
    fig.suptitle(f'Round {number} · sampled PPO and greedy performance on CS24',fontsize=13)
    fig.savefig(dest/'sampled_ppo_epochs.png',dpi=155);fig.savefig(dest/'sampled_ppo_epochs.svg');plt.close(fig)
    write_csv(dest/'sampled_ppo_epochs.csv',exported)


def query_training_roles(seeds,number,dest,colors,groups=None):
    fig,axes=plt.subplots(2,2,figsize=(9.4,6.2),sharex=True)
    groups=groups or (('Exploration',{'exploration'}),('Retained greedy reference',{'greedy_reference'}),
            ('One changed dispatch',{'single_intervention'}),('Greedy candidate updates',{'ppo_proposal','paired_return_projection','ppo_return_projection'}))
    for seed,rows in enumerate(seeds):
        if not rows:continue
        for panel,(label,roles) in zip(axes.flat,groups,strict=True):
            values=[];xx=[]
            for start in range(0,len(rows),12):
                part=rows[start:start+12];data=[int(r['completed']) for r in part if r['role'] in roles]
                if len(part)!=12 or not data:raise ValueError('Missing complete annotated dispatch intervals')
                values.append(float(np.mean(data)));xx.append(int(part[-1]['epoch']))
            panel.plot(xx,values,lw=1,color=colors[seed],label=f'Seed {seed+1}',alpha=.85)
            panel.set_title(label,fontsize=10,loc='left');panel.spines[['top','right']].set_visible(False);panel.grid(axis='y',alpha=.18)
    axes[0,0].legend(frameon=False,fontsize=8)
    for panel in axes[:,0]:panel.set_ylabel('On-time orders per episode')
    for panel in axes[-1]:panel.set_xlabel('Completed real training episodes (epoch)')
    fig.suptitle(f'Round {number} · observed returns by role, each batch of 12 real episodes',fontsize=12)
    fig.tight_layout();fig.savefig(dest/'training_roles.png',dpi=155,bbox_inches='tight');plt.close(fig)


def query_diagnostics(seeds,number,dest,colors):
    if any(rows and 'tree_joins' in rows[0] for rows in seeds):
        fig,axes=plt.subplots(2,2,figsize=(9.4,6.1),sharex=True)
        metrics=(('witness_orders','Best observed trajectory (orders)',1.),('tree_joins','Shared observed continuations',1.),
                 ('tree_loss','Policy loss on high-return decisions',1.),('portfolio_utility','Training population improvement (pp)',100.))
        for ax,(field,title,scale) in zip(axes.flat,metrics,strict=True):
            for i,rows in enumerate(seeds):
                ax.plot([int(r['epoch']) for r in rows],[scale*float(r[field]) for r in rows],color=colors[i],lw=1.2,label=f'Seed {i+1}')
            ax.set_title(title,loc='left',fontsize=10);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18)
        for ax in axes[-1]:ax.set_xlabel('Completed training episodes (epoch)')
        axes[0,0].legend(frameon=False,fontsize=8);fig.suptitle(f'Round {number} · policy improvement from observed continuations')
        fig.tight_layout();fig.savefig(dest/'tree_policy_improvement.png',dpi=155,bbox_inches='tight');plt.close(fig)
        return
    if not any(rows and 'productive_pairs' in rows[0] for rows in seeds):return
    fig,axes=plt.subplots(2,2,figsize=(9.4,6.1),sharex=True)
    metrics=(('productive_pairs','Productive interventions per four real pairs',1.),('paired_loss','Policy loss on generated paired outcomes',1.),
             ('changed_training_share','Changed actions in the 3,240 training menus (%)',100.),('transfer_utility','Estimated paired training gain (percentage points)',100.))
    for ax,(field,title,scale) in zip(axes.flat,metrics,strict=True):
        for i,rows in enumerate(seeds):
            ax.plot([int(r['epoch']) for r in rows],[scale*float(r[field]) for r in rows],color=colors[i],lw=1.1,label=f'Seed {i+1}')
        ax.set_title(title,loc='left',fontsize=10);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18)
    for ax in axes[-1]:ax.set_xlabel('Completed real training episodes (epoch)')
    axes[0,0].legend(frameon=False,fontsize=8);fig.suptitle(f'Round {number} · paired-return policy diagnostics',fontsize=12)
    fig.tight_layout();fig.savefig(dest/'query_interventions.png',dpi=155,bbox_inches='tight');plt.close(fig)


def live_curves(number,dest):
    dest.mkdir(parents=True,exist_ok=True)
    values=[];updates=[];evidence=[];role_rows=[]
    for entry in deep_entries(number):
        marker=entry.run/'progress.json'
        expected=int(json.loads(marker.read_text(encoding='utf8'))['epoch']) if marker.exists() else 0
        episodes=[];diags=[];hashes={}
        for file in sorted((entry.run/'batches').glob('*.json')):
            if len(episodes)>=expected:break
            batch=json.loads(file.read_text(encoding='utf8'))
            episodes.extend(batch['rows']);diags.append(batch['update']);hashes[file.name]=digest(file)
        if ([r['epoch'] for r in episodes]!=list(range(1,expected+1))
                or (expected>0 and expected!=diags[-1]['epoch'])):
            raise ValueError(f'Unaligned committed epochs in {entry.run}')
        values.append([float(r['eta']) for r in episodes]);updates.append(diags)
        role_rows.append(episodes)
        evidence.append(dict(seed=entry.seed,epochs=expected,committed_batches=hashes))
    if not any(values):
        raise ValueError('No training seed has committed a complete batch yet')
    colors=['#3b7395','#c05737','#328060']
    individual_epochs(values,number,dest,colors,complete=all(len(v)==1500 for v in values))
    incumbent_curve(updates,dest,colors);final_optimization(updates,number,dest,colors)
    intervention_training(updates,number,dest,colors)
    forecast_training(updates,number,dest,colors)
    query_diagnostics(updates,number,dest,colors)
    training_roles(role_rows,number,dest,colors)
    atomic_json(dest/'progress.json',dict(round=number,training_target=1500,seeds=evidence,
                figures={p.name:digest(p) for p in dest.glob('*.png')}))


def paired_comparisons(effects,cells,number,out):
    rows=read_csv(effects)
    external=('fixed','stream','rule','planner')
    chosen=[max((r for r in rows if r['family']==f),key=lambda r:float(r['eta'])) for f in external]
    grouped=read_csv(cells)
    families={'fixed':'Fixed training','stream':'Stream training','rule':'Rule','planner':'Planner',**ABLATION_LABELS}
    chosen.extend(r for r in rows if r['family'] in families and r['family'] not in external)
    selected=f'r{number:02}'
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.8,max(4.8,.34*len(chosen))),gridspec_kw={'width_ratios':[1.3,1]})
    chosen.sort(key=lambda r:float(r['lead']))
    for i,r in enumerate(chosen):
        x,lo,hi=(float(r[k])*100 for k in ('lead','lo','hi'))
        c='#365e80' if r['family'] in external else '#296858'
        ax.plot([lo,hi],[i,i],lw=2,color=c);ax.scatter([x],[i],s=28,color=c,zorder=3)
    labels=[families[r['family']]+(f' · {r["method"]}' if r['family'] in external else '') for r in chosen]
    ax.set_yticks(range(len(chosen)),labels,fontsize=8);ax.invert_yaxis();ax.axvline(0,ls=':',lw=1,color='#444')
    ax.set_xlabel('Trained policy advantage (percentage points)',fontsize=9);ax.set_title('Paired differences with 95% intervals',fontsize=11,loc='left')
    planner=next(r for r in chosen if r['family']=='planner')
    for family,method,label,c,mark in [('deep',selected,'Trained policy','#296858','o'),('prior_only',selected,'Search only','#b26338','s'),
                                      ('planner',planner['method'],'Former planner','#365e80','^')]:
        g=[r for r in grouped if r['family']==family and r['method']==method]
        y=[100*np.mean([float(r['eta']) for r in g if int(r['orders'])==n]) for n in (24,48,96)]
        bx.plot(np.arange(3),y,marker=mark,ms=5,lw=1.5,c=c,label=label)
    bx.set_xticks(np.arange(3),[24,48,96]);bx.set_xlabel('Orders per instance');bx.set_ylabel('On-time orders (%)')
    bx.set_title('Transfer by order count',fontsize=11,loc='left');bx.legend(frameon=False,fontsize=8)
    for a in (ax,bx):a.spines[['top','right']].set_visible(False);a.grid(axis='x' if a is ax else 'y',alpha=.18)
    fig.tight_layout();fig.savefig(out,dpi=155,bbox_inches='tight');plt.close(fig)


def learning_contribution(effects,seed_effects,out):
    rows=read_csv(effects)
    ranked=[(ABLATION_LABELS[r['family']],r) for r in rows if r['family'] in ABLATION_LABELS]
    strongest=max((r for r in rows if r['family'] in ('fixed','stream','planner','rule')),key=lambda r:float(r['eta']))
    ranked.append(('Strongest external',strongest))
    ranked.sort(key=lambda item:float(item[1]['lead']))
    fig,(left,right)=plt.subplots(1,2,figsize=(10.7,max(3.9,.39*len(ranked))),gridspec_kw={'width_ratios':[1.3,1]})
    for i,(label,row) in enumerate(ranked):
        mean,lo,hi=[100*float(row[k]) for k in ('lead','lo','hi')]
        left.plot([lo,hi],[i,i],lw=2,color='#336653')
        left.scatter(mean,i,s=30,color='#336653',zorder=3)
        left.annotate(f'{mean:+.2f}',(hi,i),xytext=(5,0),textcoords='offset points',va='center',fontsize=8)
    left.set_yticks(range(len(ranked)),[label for label,_ in ranked],fontsize=9)
    left.invert_yaxis();left.margins(x=.20)
    left.set_title('Case-paired mean and 95% interval',fontsize=10,loc='left')
    seed_rows=read_csv(seed_effects)
    keys=[f'{strongest["family"]}/{strongest["method"]}',
          next(r['against'] for r in seed_rows if r['against'].startswith('prior_only/')),
          next(r['against'] for r in seed_rows if r['against'].startswith('initial/'))]
    for seed,(color,mark) in enumerate(zip(('#3b7395','#c05737','#328060'),('o','s','^')),1):
        for i,key in enumerate(keys):
            row=next(r for r in seed_rows if int(r['seed'])==seed and r['against']==key)
            right.scatter(100*float(row['lead']),i+(seed-2)*.13,s=25,c=color,marker=mark,
                          label=f'Seed {seed}' if i==0 else None)
    right.set_yticks(range(3),['Strongest external','Matched search','Initial policy'],fontsize=9)
    right.invert_yaxis();right.margins(y=.3);right.legend(frameon=False,fontsize=8,ncol=3,loc='lower center')
    right.set_title('Average difference for each trained seed',fontsize=10,loc='left')
    for ax in (left,right):
        ax.set_xlabel('Trained policy advantage (percentage points)',fontsize=9)
        ax.axvline(0,ls=':',lw=1.1,color='#444')
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15)
    fig.tight_layout();fig.savefig(out,dpi=155,bbox_inches='tight');plt.close(fig)


def plot(rounds,dest):
    dest.mkdir(parents=True,exist_ok=True)
    palette=['#3b7395','#c05737','#328060','#745599','#a58229','#467e90','#bc5489','#282a35','#9c493e','#707521','#236f72','#795449']
    fig,ax=plt.subplots(figsize=(9.4,4.8))
    diag,axes=plt.subplots(2,2,figsize=(9.4,6.3),sharex=True)
    records=[];diagnostics=[]
    fields=optimization_fields([read_csv(deep_entries(rounds[-1])[0].run/'updates.csv')])
    for idx,n in enumerate(rounds):
        label=f'DRL round {n}'
        color=palette[idx%len(palette)]
        values=[];us=[];role_rows=[]
        for e in deep_entries(n):
            runs=read_csv(e.run/'epochs.csv')
            if [int(r['epoch']) for r in runs]!=list(range(1,1501)):
                raise ValueError('Unaligned epoch history')
            values.append([float(r['eta']) for r in runs])
            role_rows.append(runs)
            records.extend(dict(round=n,seed=e.seed,**r) for r in runs)
            update_rows=read_csv(e.run/'updates.csv')
            us.append(update_rows)
            diagnostics.extend(dict(round=n,seed=e.seed,**r) for r in update_rows)
        curve(ax,values,label,color,show_raw=idx==len(rounds)-1)
        for (metric,title),panel in zip(fields,axes.flat,strict=True):
            for j,seed in enumerate(us):
                if metric not in seed[0]:
                    continue
                xx=[int(r['epoch']) for r in seed];yy=[float(r[metric]) for r in seed]
                panel.plot(xx,yy,color=color,lw=.8,alpha=.55,label=label if j==0 else None)
            panel.set_title(title,fontsize=10,loc='left')
    ax.axhline(75,color='#31343a',ls='--',lw=1.2,label='Legal rollout (18/24)')
    ax.axhline(100*19/24,color='#77797e',ls=':',lw=1.1,label='Offline upper bound (19/24)')
    ax.set(xlabel='Completed training episodes (epoch)',ylabel='On-time orders (%)',xlim=(1,1500),
           title='CS24 fixed-instance training · trailing 50-episode means')
    ax.legend(ncol=2,fontsize=8,frameon=False,loc='lower right')
    axes[1,0].set_xlabel('Completed training epochs');axes[1,1].set_xlabel('Completed training epochs')
    axes[0,0].legend(frameon=False,fontsize=8)
    for panel in (ax,*axes.flat):
        panel.spines[['top','right']].set_visible(False)
        panel.grid(axis='y',alpha=.18)
    for f,name in ((fig,'training'),(diag,'optimization')):
        f.tight_layout();f.savefig(dest/f'{name}.png',dpi=155,bbox_inches='tight');plt.close(f)
    individual_epochs(values,rounds[-1],dest,palette)
    recourse_diagnostics(us,rounds[-1],dest,palette)
    incumbent_curve(us,dest,palette)
    final_optimization(us,rounds[-1],dest,palette)
    intervention_training(us,rounds[-1],dest,palette)
    forecast_training(us,rounds[-1],dest,palette)
    query_diagnostics(us,rounds[-1],dest,palette)
    training_roles(role_rows,rounds[-1],dest,palette)
    write_csv(dest/'epochs.csv',records);write_csv(dest/'optimizer.csv',diagnostics)
    # Keep all 11 historical methods readable in a separate panel.
    by={}
    for e in roster():
        if e.family!='fixed' or not (e.run/'completion_manifest.json').exists(): continue
        source=e.run/'epochs.json'
        if not source.exists(): continue
        part=json.loads(source.read_text(encoding='utf-8'))['rows']
        by.setdefault(e.method,[]).append([float(r['eta']) for r in part])
    if len(by)==11 and all(len(v)==3 for v in by.values()):
        fig,axes2=plt.subplots(2,1,figsize=(9.4,6.9),sharex=True,sharey=True)
        for group,panel in zip((('full','no_graph','no_scenario','no_demo','impact_only'),
                                ('dqn','ddqn','a2c','ppo','hgnn','dual_attention')),axes2):
            for i,method in enumerate(group):
                curve(panel,by[method],method,palette[i])
            curve(panel,values,f'Proposed (round {rounds[-1]})','#1f2728')
            panel.lines[-1].set_linewidth(2.5)
            panel.legend(ncol=3,frameon=False,fontsize=8);panel.set_ylabel('On-time orders (%)')
            panel.spines[['top','right']].set_visible(False);panel.grid(axis='y',alpha=.18)
        axes2[0].set_title('Fixed-instance training · proposed policy and equal-epoch comparators')
        axes2[1].set_xlabel('Completed training episodes (epoch)')
        fig.tight_layout();fig.savefig(dest/'control_training.png',dpi=155,bbox_inches='tight');plt.close(fig)
    files=[p for p in dest.iterdir() if p.suffix in ('.csv','.png')]
    atomic_json(dest/'curves_manifest.json',dict(rounds=rounds,seeds=[1,2,3],epochs=1500,
                average='trailing 50 then equal training-seed mean; band is seed range',files={p.name:digest(p) for p in files}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--rounds',nargs='+',type=int);group.add_argument('--progress',type=int)
    p.add_argument('--out',type=Path);a=p.parse_args()
    if a.progress is not None:
        live_curves(a.progress,a.out or STUDY/'progress'/f'r{a.progress:02}')
    else:
        plot(a.rounds,a.out or STUDY/'curves')
