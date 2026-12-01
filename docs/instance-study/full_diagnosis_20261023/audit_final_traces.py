"""Read sealed evaluation traces; no inference or simulator call."""
from analyze_readonly import *
from result.storage import read_csv
from result.recording import verify

rows=[]
for r in read_csv(STUDY/'instance.csv'):
    folder=STUDY/'evaluations'/r['evaluation_key'];complete=json.loads((folder/'complete.json').read_text())
    raw=folder/complete['raw_directory'];assert digest(folder/complete['raw_manifest'])==complete['raw_sha256'];verify(raw)
    decisions=list(records(raw,'decisions'));orders=list(records(raw,'orders'))
    changes=[];waits=[];corrected=[]
    for d in decisions:
        m=d.get('model')
        if any(x.get('wait') for x in d['candidates']):
            ix=next(i for i,x in enumerate(d['candidates']) if x.get('wait'))
            waits.append(dict(step=d['step'],selected=d['action_index']==ix,p=m['probabilities'][ix] if m else None))
        if not m:continue
        original=int(np.argmax(m['probabilities']));base=int(np.argmax(m['base_scores']))
        assert original==d['action_index']
        if original!=base:changes.append(dict(step=d['step'],base=base,full=original,action=d['action']))
        corrected.append(max(abs(v) for v in m['correction']))
    rows.append(dict(method=r['variant'],seed=int(r['seed']),eta=float(r['eta']),decisions=len(decisions),
        waits=sum(d['info']['noop'] for d in decisions),wait_available_states=len(waits),
        base_argmax_changes=changes,max_correction=max(corrected,default=0),
        sum_rewards=sum(d['reward'] for d in decisions),fulfilled_orders=[x['order'] for x in orders if x['outcome']==1],
        failed_orders=[x['order'] for x in orders if x['outcome']==0]))
    assert abs(rows[-1]['sum_rewards']-float(r['eta']))<1e-10
atomic_json(OUT/'final_trace_audit.json',rows)
print(json.dumps({'evaluation_traces_verified':len(rows),'full_residual_argmax_changes':[len(r['base_argmax_changes']) for r in rows if r['method']=='full']}))
