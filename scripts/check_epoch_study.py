"""Isolated two-process micro acceptance for epoch stopping; never starts a full study."""
import _bootstrap
import json
import time
from configs.experiment import ROOT,config,matrix
from data.benchmark import prepare
from result import instance
from result.acceptance import verify_job,verify_assets
from result.engineering import counted,summarize
from result.provenance import source_hash,runtime_info
from result.storage import atomic_json,digest,run_lock
from scripts.pipeline import prepare_study,execute


def main():
    c=config(True);c['training']['environments']=8
    root=ROOT/'result/engineering/epoch_protocol'/source_hash()[:12];data=root/'data'
    with run_lock(root):
        start=time.perf_counter();before=summarize()['charged_upper_bound']
        with counted('epoch-protocol:parent'):
            case=prepare(c,data)['splits']['contested_small'][0];c['instance_study']['selected_instance']=case
            specs=matrix(c,'instance',[case]);prepare_study(c,root,data,specs)
            execution=execute(specs,root,data,2,specs)
            instance.evaluate(root,data,c,specs);instance.exact(root,data,c)
            instance.aggregate(root,data,c,specs);instance.export(root,data,c,specs)
            for s in specs:verify_job(root/'runs'/s.name,s)
            verify_assets(root/'paper_assets')
        trained=summarize()['charged_upper_bound']
        with counted('epoch-protocol:reuse'):
            reused=execute(specs,root,data,2,specs)
            instance.evaluate(root,data,c,specs);instance.exact(root,data,c)
            instance.aggregate(root,data,c,specs);instance.export(root,data,c,specs)
        after=summarize()['charged_upper_bound']
        assert all(r['reused'] for r in reused) and after==trained
        fresh=[r for r in execution if not r['reused']]
        overlap=(len({r['pid'] for r in fresh})==2 and max(r['started'] for r in fresh)<min(r['ended'] for r in fresh)) if fresh else None
        if fresh:assert overlap
        proof=dict(source=source_hash(),runtime=runtime_info(),root=root.relative_to(ROOT).as_posix(),
            seconds=time.perf_counter()-start,interactions=trained-before,reuse_interactions=after-trained,
            jobs=execution,real_process_overlap=overlap,assets=digest(root/'paper_assets/manifest.json'),
            new_full_training_started=False)
        evidence=ROOT/'docs/instance-study/epoch_pipeline_evidence.json'
        if not fresh and evidence.exists():
            previous=json.loads(evidence.read_text())
            if previous['source']==proof['source']:
                proof['first_execution']=previous.get('first_execution',
                    {k:previous[k] for k in ('jobs','seconds','interactions','real_process_overlap')})
        atomic_json(evidence,proof)
        print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
