"""Measure cold worker readiness before terminating the same fault-injection worker used by pytest."""
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
import torch
from agent.training import train
from configs.experiment import config
from result.recording import verify
from result.storage import atomic_json, digest
from test_acceptance import _train_until_reserved


def main():
    torch.set_num_threads(1)
    qa = ROOT/'result/redesign_pilot_20261127/qa'
    base = qa/f'recovery_{time.time_ns()}'
    run, data = base/'r', base/'d'
    ctx = mp.get_context('spawn')
    ready = ctx.Event()
    child = ctx.Process(target=_train_until_reserved, args=(run,data,ready))
    start = time.monotonic()
    child.start()
    try:
        if not ready.wait(120):
            raise TimeoutError('Worker did not reach the committed reservation within the probe window')
        seconds = time.monotonic()-start
    finally:
        if child.is_alive():
            child.terminate()
        child.join(10)
    if child.is_alive():
        raise RuntimeError('Fault-injection worker survived termination')
    reserved = json.loads((run/'budget.json').read_text())['charged_upper_bound']
    prior = torch.load(run/'checkpoint_last.pt',weights_only=False)['steps']
    c = config(True)
    c['method']='hgnn'
    c['training']['milestones']=[32,64,128]
    out = train(c,run,9,128,data)
    last = torch.load(run/'checkpoint_last.pt',weights_only=False)
    if not (reserved>prior and out['steps']==last['steps']==128 and last['lost_upper_bound']==reserved-prior):
        raise AssertionError('Recovered budget does not reconcile')
    verify(run/'raw')
    row = dict(worker_ready_seconds=seconds,timeout_seconds=120,committed_before_termination=prior,
               reserved_before_termination=reserved,recovered_final_steps=out['steps'],
               reconciled_lost_upper_bound=last['lost_upper_bound'],raw_manifest=digest(run/'raw/manifest.json'))
    atomic_json(qa/'cold_recovery.json',row)
    print(row,flush=True)


if __name__ == '__main__':
    main()
