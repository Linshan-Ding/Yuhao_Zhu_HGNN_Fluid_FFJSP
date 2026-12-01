"""Display the terminal order consequences of each dispatch on two physically replayed PPO paths."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from _bootstrap import ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from environment.public import SchedulingEnv
from result.storage import digest, object_hash, write_csv


DEST = ROOT/'docs/drl-epoch-pilot/evidence/engineering'


def settled_prefixes(source):
    with ZipFile(source) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        members = manifest['files']
        if set(archive.namelist()) != {*members, 'manifest.json'} or len(archive.namelist()) != len(members)+1:
            raise ValueError('Incomplete return attribution archive')
        for name, expected in members.items():
            if sha256(archive.read(name)).hexdigest()!=expected:
                raise ValueError(f'Changed return attribution input {name}')
        result = json.loads(archive.read(next(k for k in members if k.endswith('/fixed_ppo_credit.json'))))
        case = ROOT/'data/instances/fixed2/cases'/f'{result["case"]}.csv'
        if digest(case)!=result['case_sha256']:
            raise ValueError('The evidence uses a different fixed shop')
        shop = load_instance_csv(case)
        episodes=[]
        for audit in result['verified_prefixes']:
            seed,epoch,identity = audit['seed'],audit['epoch'],audit['trace_sha256']
            source_batch = next(b for b in result['batches'] if b['seed']==seed and any(r['epoch']==epoch for r in b['rows']))
            batch = json.loads(archive.read(source_batch['source']))
            row = next(r for r in batch['rows'] if r['epoch']==epoch)
            trace = result['distinct_trajectories'][identity]
            if row['role']!='on_policy_ppo' or object_hash(row['actions'])!=identity or row['completed']!=trace['completed']:
                raise ValueError('The credited path is not the recorded on-policy sample')
            terminal = trace['reference_completed']+np.r_[0,np.cumsum(trace['gains'])]
            if (terminal[audit['prefixes']].tolist()!=audit['counts'] or terminal[-1]!=row['completed']
                    or len(terminal)!=len(row['actions'])+1):
                raise ValueError('Cold-start prefix replays disagree with the plotted terminal orders')
            changes={c['step']+1:c for c in trace['decisions']}
            env = SchedulingEnv(shop,environment_config(config()))
            points=[]
            for pos, action in enumerate(row['actions'],1):
                if pos in changes:
                    change = changes[pos]
                    visible=set(env.public_state().original_ids.tolist())
                    won,lost=change['gained_orders'],change['lost_orders']
                    arrived=sum(o in visible for o in won)-sum(o in visible for o in lost)
                    future=sum(o not in visible for o in won)-sum(o not in visible for o in lost)
                    if ((arrived,future)!=(change['arrived_gain'],change['future_gain'])
                            or terminal[pos]-terminal[pos-1]!=arrived+future):
                        raise ValueError('The public arrival boundary disagrees with the credited terminal orders')
                    points.append(dict(seed=seed,epoch=epoch,dispatch=pos,shop_time=float(env.now),
                        arrived_orders=len(visible),orders=shop.order_count,terminal_completed=int(terminal[pos]),
                        arrived_gain=arrived,future_gain=future,changed_orders=len(won)+len(lost)))
                env.step(tuple(action))
            if not env.done or env.truncated or env.n_completed!=row['completed']:
                raise ValueError('The plotted PPO path did not physically settle as recorded')
            episodes.append((audit,terminal,points))
    return episodes


def draw(source, dest):
    episodes=settled_prefixes(source)
    dest.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(len(episodes),2,figsize=(10.2,5.5),width_ratios=(2.1,1),squeeze=False)
    for n,(audit,values,points) in enumerate(episodes):
        path,cohort=axes[n]
        path.step(np.arange(len(values)),values,where='post',lw=1.8,color='#343c54')
        for predicate,marker,color,label in (
            (lambda c:c['arrived_gain']+c['future_gain']!=0,'o','#007f73','Net change'),
            (lambda c:c['arrived_gain']+c['future_gain']==0 and c['changed_orders']>0,'D','#b5752c','Orders exchanged'),
            (lambda c:c['changed_orders']==0,'x','#8a8f98','Same order outcomes')):
            subset=[c for c in points if predicate(c)]
            path.scatter([c['dispatch'] for c in subset],[c['terminal_completed'] for c in subset],s=29,
                         marker=marker,color=color,zorder=3,label=label)
        selected=[c for c in points if c['arrived_gain']+c['future_gain']!=0]
        y=np.arange(len(selected));height=.30
        for offset,key,label,color in ((-height/2,'arrived_gain','Already arrived','#355c80'),
                                      (height/2,'future_gain','Future arrivals','#df983c')):
            vals=[c[key] for c in selected]
            cohort.barh(y+offset,vals,height=height,color=color,label=label)
            for yy,val in zip(y+offset,vals,strict=True):
                if val:cohort.text(val+(.06 if val>=0 else -.06),yy,f'{val:+d}',ha='left' if val>=0 else 'right',va='center',fontsize=8)
        cohort.set_yticks(y,[f'Dispatch {c["dispatch"]}' for c in selected]);cohort.invert_yaxis()
        cohort.axvline(0,color='#686d75',lw=.7);cohort.set_xlim(-1.55,2.55);cohort.set_xticks([-1,0,1,2]);cohort.grid(axis='x',alpha=.14)
        path.set_title(f'Seed {audit["seed"]} · PPO training epoch {audit["epoch"]}',loc='left',fontsize=11)
        path.set(yticks=range(int(values.min()),int(values.max())+1),ylim=(values.min()-.32,values.max()+.36),
                 xlim=(-1,len(values)),ylabel='Terminal orders on time');path.grid(axis='y',alpha=.17)
        for ax in (path,cohort):ax.spines[['top','right']].set_visible(False)
    axes[0,1].set_title('Net change by order cohort',loc='left',fontsize=11)
    axes[-1,0].set_xlabel('PPO dispatches executed before reference takes over')
    axes[-1,1].set_xlabel('Orders gained or lost')
    fig.suptitle('Why two sampled schedules gained three orders on CS24',x=.08,ha='left',fontsize=15,y=.986)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower left',bbox_to_anchor=(.07,.004),ncol=3,frameon=False,fontsize=8)
    handles,labels=axes[0,1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower left',bbox_to_anchor=(.655,.004),ncol=2,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.08,right=.97,top=.85,bottom=.17,hspace=.53,wspace=.35)
    for ext in ('png','svg'):
        fig.savefig(dest/f'r12_prefix_returns.{ext}',dpi=170,facecolor='white')
    plt.close(fig)
    write_csv(dest/'r12_prefix_returns.csv',(c for _,_,points in episodes for c in points))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEST/'r12_training_order_credit.zip')
    parser.add_argument('--out',type=Path,default=DEST)
    opts=parser.parse_args();draw(opts.source,opts.out)
